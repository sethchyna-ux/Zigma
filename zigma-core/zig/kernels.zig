const std = @import("std");
const builtin = @import("builtin");

const Vec8f = @Vector(8, f32);
const Vec8h = @Vector(8, f16);
const Vec8u = @Vector(8, u32);
const Vec8u16 = @Vector(8, u16);
const Vec8s5 = @Vector(8, u5);
const Vec4f = @Vector(4, f32);
const Vec4d = @Vector(4, f64);

pub export fn zigma_zig_kernel_abi_version() callconv(.c) u32 {
    return 1;
}

pub export fn zigma_zig_simd_width_f32() callconv(.c) u32 {
    return 8;
}

inline fn loadVec8f(ptr: [*]const f32, idx: usize) Vec8f {
    const arr: [8]f32 = ptr[idx..][0..8].*;
    return arr;
}

inline fn storeVec8f(ptr: [*]f32, idx: usize, vec: Vec8f) void {
    const arr: [8]f32 = vec;
    ptr[idx..][0..8].* = arr;
}

pub export fn zigma_check_finite_f32(ptr_opt: ?[*]const f32, len: usize) callconv(.c) u8 {
    if (len == 0) return 1;
    const ptr = ptr_opt orelse return 0;

    const abs_mask: Vec8u = @splat(0x7FFF_FFFF);
    const exp_mask: Vec8u = @splat(0x7F80_0000);

    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const v = loadVec8f(ptr, i);
        const bits: Vec8u = @bitCast(v);
        const abs_bits = bits & abs_mask;
        const ok = @reduce(.And, abs_bits < exp_mask);
        if (!ok) return 0;
    }
    while (i < len) : (i += 1) {
        if (!std.math.isFinite(ptr[i])) return 0;
    }
    return 1;
}

pub export fn zigma_check_grad_sq_finite_f32(ptr_opt: ?[*]const f32, len: usize) callconv(.c) u8 {
    if (len == 0) return 1;
    const ptr = ptr_opt orelse return 0;

    const abs_mask: Vec8u = @splat(0x7FFF_FFFF);
    const exp_mask: Vec8u = @splat(0x7F80_0000);

    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const v = loadVec8f(ptr, i);
        const sq = v * v;
        const v_bits: Vec8u = @bitCast(v);
        const sq_bits: Vec8u = @bitCast(sq);
        const v_ok = @reduce(.And, (v_bits & abs_mask) < exp_mask);
        const sq_ok = @reduce(.And, (sq_bits & abs_mask) < exp_mask);
        if (!v_ok or !sq_ok) return 0;
    }
    while (i < len) : (i += 1) {
        const x = ptr[i];
        if (!std.math.isFinite(x) or !std.math.isFinite(x * x)) return 0;
    }
    return 1;
}

pub export fn zigma_adamw_step_f32(
    w_opt: ?[*]f32,
    g_opt: ?[*]const f32,
    m_opt: ?[*]f32,
    v_opt: ?[*]f32,
    len: usize,
    b1: f32,
    one_minus_b1: f32,
    b2: f32,
    one_minus_b2: f32,
    inv_c1: f32,
    inv_c2: f32,
    lr: f32,
    wd: f32,
    eps: f32,
) callconv(.c) void {
    if (len == 0) return;
    const w = w_opt orelse return;
    const g = g_opt orelse return;
    const m = m_opt orelse return;
    const v = v_opt orelse return;

    const vb1: Vec8f = @splat(b1);
    const vom_b1: Vec8f = @splat(one_minus_b1);
    const vb2: Vec8f = @splat(b2);
    const vom_b2: Vec8f = @splat(one_minus_b2);
    const vinv_c1: Vec8f = @splat(inv_c1);
    const vinv_c2: Vec8f = @splat(inv_c2);
    const vneg_lr: Vec8f = @splat(-lr);
    const vwd: Vec8f = @splat(wd);
    const veps: Vec8f = @splat(eps);

    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const wv = loadVec8f(w, i);
        const gv = loadVec8f(g, i);
        var mv = loadVec8f(m, i);
        var vv = loadVec8f(v, i);

        mv = @mulAdd(Vec8f, vb1, mv, vom_b1 * gv);
        vv = @mulAdd(Vec8f, vb2, vv, vom_b2 * (gv * gv));

        const denom = @sqrt(vv * vinv_c2) + veps;
        const step_dir = (mv * vinv_c1) / denom;
        const upd = @mulAdd(Vec8f, vwd, wv, step_dir);
        const new_w = @mulAdd(Vec8f, vneg_lr, upd, wv);

        storeVec8f(m, i, mv);
        storeVec8f(v, i, vv);
        storeVec8f(w, i, new_w);
    }

    while (i < len) : (i += 1) {
        const g_val = g[i];
        const m_val = b1 * m[i] + one_minus_b1 * g_val;
        const v_val = b2 * v[i] + one_minus_b2 * g_val * g_val;
        m[i] = m_val;
        v[i] = v_val;
        const w_val = w[i];
        const upd = (m_val * inv_c1) / (@sqrt(v_val * inv_c2) + eps) + wd * w_val;
        w[i] = w_val - lr * upd;
    }
}

pub export fn zigma_grad_norm_sq_f64(g_opt: ?[*]const f32, len: usize) callconv(.c) f64 {
    if (len == 0) return 0.0;
    const g = g_opt orelse return 0.0;

    var acc0: Vec4d = @splat(0.0);
    var acc1: Vec4d = @splat(0.0);

    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const raw: [8]f32 = g[i..][0..8].*;
        const lo_f: Vec4f = raw[0..4].*;
        const hi_f: Vec4f = raw[4..8].*;
        const lo_d: Vec4d = @floatCast(lo_f);
        const hi_d: Vec4d = @floatCast(hi_f);
        acc0 = @mulAdd(Vec4d, lo_d, lo_d, acc0);
        acc1 = @mulAdd(Vec4d, hi_d, hi_d, acc1);
    }

    var total: f64 = @reduce(.Add, acc0 + acc1);
    while (i < len) : (i += 1) {
        const val: f64 = @floatCast(g[i]);
        total += val * val;
    }
    return total;
}

pub export fn zigma_scale_f32(g_opt: ?[*]f32, len: usize, scale: f32) callconv(.c) void {
    if (len == 0) return;
    const g = g_opt orelse return;

    const vscale: Vec8f = @splat(scale);
    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const gv = loadVec8f(g, i);
        storeVec8f(g, i, gv * vscale);
    }
    while (i < len) : (i += 1) {
        g[i] *= scale;
    }
}

pub export fn zigma_gemv_row_major_f32(
    x_opt: ?[*]const f32,
    w_opt: ?[*]const f32,
    k: usize,
    n: usize,
    out_opt: ?[*]f32,
) callconv(.c) void {
    if (n == 0) return;
    const out = out_opt orelse return;
    @memset(out[0..n], 0.0);
    if (k == 0) return;
    const x = x_opt orelse return;
    const w = w_opt orelse return;

    var i: usize = 0;
    while (i + 4 <= k) : (i += 4) {
        const x0 = x[i];
        const x1 = x[i + 1];
        const x2 = x[i + 2];
        const x3 = x[i + 3];
        if (x0 == 0.0 and x1 == 0.0 and x2 == 0.0 and x3 == 0.0) continue;

        const vx0: Vec8f = @splat(x0);
        const vx1: Vec8f = @splat(x1);
        const vx2: Vec8f = @splat(x2);
        const vx3: Vec8f = @splat(x3);

        const r0 = w + i * n;
        const r1 = r0 + n;
        const r2 = r1 + n;
        const r3 = r2 + n;

        var j: usize = 0;
        while (j + 8 <= n) : (j += 8) {
            var acc = loadVec8f(out, j);
            acc = @mulAdd(Vec8f, vx0, loadVec8f(r0, j), acc);
            acc = @mulAdd(Vec8f, vx1, loadVec8f(r1, j), acc);
            acc = @mulAdd(Vec8f, vx2, loadVec8f(r2, j), acc);
            acc = @mulAdd(Vec8f, vx3, loadVec8f(r3, j), acc);
            storeVec8f(out, j, acc);
        }
        while (j < n) : (j += 1) {
            out[j] += x0 * r0[j] + x1 * r1[j] + x2 * r2[j] + x3 * r3[j];
        }
    }

    while (i < k) : (i += 1) {
        const xi = x[i];
        if (xi == 0.0) continue;
        const vxi: Vec8f = @splat(xi);
        const row = w + i * n;
        var j: usize = 0;
        while (j + 8 <= n) : (j += 8) {
            const acc = loadVec8f(out, j);
            const updated = @mulAdd(Vec8f, vxi, loadVec8f(row, j), acc);
            storeVec8f(out, j, updated);
        }
        while (j < n) : (j += 1) {
            out[j] += xi * row[j];
        }
    }
}

pub export fn zigma_accumulate_weighted_v_f32(
    scores_opt: ?[*]const f32,
    v_opt: ?[*]const f32,
    scores_len: usize,
    d_model: usize,
    head_offset: usize,
    head_dim: usize,
    out_opt: ?[*]f32,
) callconv(.c) void {
    if (head_dim == 0) return;
    const out = out_opt orelse return;
    @memset(out[0..head_dim], 0.0);
    if (scores_len == 0) return;
    const scores = scores_opt orelse return;
    const v = v_opt orelse return;

    var j: usize = 0;
    while (j < scores_len) : (j += 1) {
        const weight = scores[j];
        if (weight == 0.0) continue;
        const vw: Vec8f = @splat(weight);
        const v_row = v + (j * d_model + head_offset);

        var d: usize = 0;
        while (d + 8 <= head_dim) : (d += 8) {
            const acc = loadVec8f(out, d);
            const updated = @mulAdd(Vec8f, vw, loadVec8f(v_row, d), acc);
            storeVec8f(out, d, updated);
        }
        while (d < head_dim) : (d += 1) {
            out[d] += weight * v_row[d];
        }
    }
}

pub export fn zigma_rmsnorm_f32(
    x_opt: ?[*]const f32,
    gamma_opt: ?[*]const f32,
    seq_len: usize,
    d_model: usize,
    eps: f32,
    out_opt: ?[*]f32,
) callconv(.c) void {
    if (seq_len == 0 or d_model == 0) return;
    const x = x_opt orelse return;
    const gamma = gamma_opt orelse return;
    const out = out_opt orelse return;

    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d_model));
    var s: usize = 0;
    while (s < seq_len) : (s += 1) {
        const row_x = x + s * d_model;
        const row_out = out + s * d_model;

        var acc_vec: Vec8f = @splat(0.0);
        var d: usize = 0;
        while (d + 8 <= d_model) : (d += 8) {
            const xv = loadVec8f(row_x, d);
            acc_vec = @mulAdd(Vec8f, xv, xv, acc_vec);
        }
        var sum_sq: f32 = @reduce(.Add, acc_vec);
        while (d < d_model) : (d += 1) {
            const xv = row_x[d];
            sum_sq += xv * xv;
        }

        const inv_rms: f32 = 1.0 / @sqrt(sum_sq * inv_d + eps);
        const vinv: Vec8f = @splat(inv_rms);

        d = 0;
        while (d + 8 <= d_model) : (d += 8) {
            const xv = loadVec8f(row_x, d);
            const gv = loadVec8f(gamma, d);
            storeVec8f(row_out, d, (xv * vinv) * gv);
        }
        while (d < d_model) : (d += 1) {
            row_out[d] = row_x[d] * inv_rms * gamma[d];
        }
    }
}

pub export fn zigma_swiglu_f32(
    gate_opt: ?[*]const f32,
    up_opt: ?[*]const f32,
    len: usize,
    out_opt: ?[*]f32,
) callconv(.c) void {
    if (len == 0) return;
    const gate = gate_opt orelse return;
    const up = up_opt orelse return;
    const out = out_opt orelse return;

    const vones: Vec8f = @splat(1.0);
    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const gv = loadVec8f(gate, i);
        const uv = loadVec8f(up, i);
        const silu = gv / (vones + @exp(-gv));
        storeVec8f(out, i, silu * uv);
    }
    while (i < len) : (i += 1) {
        const g = gate[i];
        const silu = g / (1.0 + @exp(-g));
        out[i] = silu * up[i];
    }
}

pub export fn zigma_pack_bf16(
    src_opt: ?[*]const f32,
    len: usize,
    dst_bytes_opt: ?[*]u8,
) callconv(.c) void {
    if (len == 0) return;
    const src = src_opt orelse return;
    const dst_bytes = dst_bytes_opt orelse return;

    const abs_mask: Vec8u = @splat(0x7FFF_FFFF);
    const inf_bits: Vec8u = @splat(0x7F80_0000);
    const round_base: Vec8u = @splat(0x0000_7FFF);
    const ones_u: Vec8u = @splat(1);
    const nan_quiesce: Vec8u = @splat(0x0040);
    const shift16: Vec8s5 = @splat(16);

    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const fv = loadVec8f(src, i);
        const bits: Vec8u = @bitCast(fv);
        const abs_bits = bits & abs_mask;
        const shifted = bits >> shift16;

        const is_nan = abs_bits > inf_bits;
        const is_inf = abs_bits == inf_bits;

        const bias = round_base + (shifted & ones_u);
        const rounded = (bits +% bias) >> shift16;
        const nan_val = shifted | nan_quiesce;

        const with_inf = @select(u32, is_inf, shifted, rounded);
        const final_u32 = @select(u32, is_nan, nan_val, with_inf);
        const bf16_vec: Vec8u16 = @truncate(final_u32);

        if (comptime builtin.cpu.arch.endian() == .little) {
            const packed_bytes: [16]u8 = @bitCast(bf16_vec);
            dst_bytes[i * 2 ..][0..16].* = packed_bytes;
        } else {
            const lanes: [8]u16 = bf16_vec;
            for (lanes, 0..) |val, k| {
                std.mem.writeInt(u16, dst_bytes[(i + k) * 2 ..][0..2], val, .little);
            }
        }
    }

    while (i < len) : (i += 1) {
        const bits: u32 = @bitCast(src[i]);
        const abs_bits = bits & 0x7FFF_FFFF;
        const bf16_bits: u16 = if (abs_bits > 0x7F80_0000)
            @as(u16, @truncate(bits >> 16)) | 0x0040
        else if (abs_bits == 0x7F80_0000)
            @truncate(bits >> 16)
        else blk: {
            const bias: u32 = 0x0000_7FFF + ((bits >> 16) & 1);
            break :blk @truncate((bits +% bias) >> 16);
        };
        std.mem.writeInt(u16, dst_bytes[i * 2 ..][0..2], bf16_bits, .little);
    }
}

pub export fn zigma_unpack_bf16(
    src_bytes_opt: ?[*]const u8,
    len_elems: usize,
    dst_opt: ?[*]f32,
) callconv(.c) void {
    if (len_elems == 0) return;
    const src_bytes = src_bytes_opt orelse return;
    const dst = dst_opt orelse return;

    const shift16: Vec8s5 = @splat(16);
    var i: usize = 0;
    if (comptime builtin.cpu.arch.endian() == .little) {
        while (i + 8 <= len_elems) : (i += 8) {
            const raw: [16]u8 = src_bytes[i * 2 ..][0..16].*;
            const bf16_vec: Vec8u16 = @bitCast(raw);
            const u32_vec: Vec8u = bf16_vec;
            const expanded: Vec8u = u32_vec << shift16;
            const fv: Vec8f = @bitCast(expanded);
            storeVec8f(dst, i, fv);
        }
    }

    while (i < len_elems) : (i += 1) {
        const bf16_bits: u32 = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        dst[i] = @bitCast(bf16_bits << 16);
    }
}

pub export fn zigma_pack_fp16_le(
    src_opt: ?[*]const f32,
    len: usize,
    dst_bytes_opt: ?[*]u8,
) callconv(.c) u8 {
    if (len == 0) return 1;
    const src = src_opt orelse return 0;
    const dst_bytes = dst_bytes_opt orelse return 0;

    const abs_mask: Vec8u = @splat(0x7FFF_FFFF);
    const exp_mask: Vec8u = @splat(0x7F80_0000);
    const min_bound: Vec8f = @splat(-65504.0);
    const max_bound: Vec8f = @splat(65504.0);

    var i: usize = 0;
    while (i + 8 <= len) : (i += 8) {
        const v = loadVec8f(src, i);
        const bits: Vec8u = @bitCast(v);
        const abs_bits = bits & abs_mask;
        const non_finite = @reduce(.Or, abs_bits >= exp_mask);
        if (non_finite) return 0;

        const clamped = @min(@max(v, min_bound), max_bound);
        const h_vec: Vec8h = @floatCast(clamped);
        const u16_vec: Vec8u16 = @bitCast(h_vec);

        if (comptime builtin.cpu.arch.endian() == .little) {
            const packed_bytes: [16]u8 = @bitCast(u16_vec);
            dst_bytes[i * 2 ..][0..16].* = packed_bytes;
        } else {
            const lanes: [8]u16 = u16_vec;
            for (lanes, 0..) |val, k| {
                std.mem.writeInt(u16, dst_bytes[(i + k) * 2 ..][0..2], val, .little);
            }
        }
    }

    while (i < len) : (i += 1) {
        const x = src[i];
        if (!std.math.isFinite(x)) return 0;
        const clamped = std.math.clamp(x, -65504.0, 65504.0);
        const h: f16 = @floatCast(clamped);
        const u: u16 = @bitCast(h);
        std.mem.writeInt(u16, dst_bytes[i * 2 ..][0..2], u, .little);
    }
    return 1;
}

pub export fn zigma_unpack_fp16_le(
    src_bytes_opt: ?[*]const u8,
    len_elems: usize,
    dst_opt: ?[*]f32,
) callconv(.c) void {
    if (len_elems == 0) return;
    const src_bytes = src_bytes_opt orelse return;
    const dst = dst_opt orelse return;

    var i: usize = 0;
    if (comptime builtin.cpu.arch.endian() == .little) {
        while (i + 8 <= len_elems) : (i += 8) {
            const raw: [16]u8 = src_bytes[i * 2 ..][0..16].*;
            const u16_vec: Vec8u16 = @bitCast(raw);
            const h_vec: Vec8h = @bitCast(u16_vec);
            const fv: Vec8f = @floatCast(h_vec);
            storeVec8f(dst, i, fv);
        }
    }

    while (i < len_elems) : (i += 1) {
        const u: u16 = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        const h: f16 = @bitCast(u);
        dst[i] = @floatCast(h);
    }
}

pub export fn zigma_hwc_u8_to_chw_f32(
    src_opt: ?[*]const u8,
    w: usize,
    h: usize,
    dst_opt: ?[*]f32,
) callconv(.c) void {
    const plane = w * h;
    if (plane == 0) return;
    const src = src_opt orelse return;
    const dst = dst_opt orelse return;

    const scale: Vec8f = @splat(1.0 / 127.5);
    const ones: Vec8f = @splat(1.0);

    var p: usize = 0;
    while (p + 8 <= plane) : (p += 8) {
        var r_raw: [8]f32 = undefined;
        var g_raw: [8]f32 = undefined;
        var b_raw: [8]f32 = undefined;
        inline for (0..8) |k| {
            const base = (p + k) * 3;
            r_raw[k] = @floatFromInt(src[base]);
            g_raw[k] = @floatFromInt(src[base + 1]);
            b_raw[k] = @floatFromInt(src[base + 2]);
        }
        const rv: Vec8f = @as(Vec8f, r_raw) * scale - ones;
        const gv: Vec8f = @as(Vec8f, g_raw) * scale - ones;
        const bv: Vec8f = @as(Vec8f, b_raw) * scale - ones;

        storeVec8f(dst, p, rv);
        storeVec8f(dst, plane + p, gv);
        storeVec8f(dst, 2 * plane + p, bv);
    }

    while (p < plane) : (p += 1) {
        const base = p * 3;
        dst[p] = @as(f32, @floatFromInt(src[base])) / 127.5 - 1.0;
        dst[plane + p] = @as(f32, @floatFromInt(src[base + 1])) / 127.5 - 1.0;
        dst[2 * plane + p] = @as(f32, @floatFromInt(src[base + 2])) / 127.5 - 1.0;
    }
}

pub export fn zigma_patchify_rgb_f32(
    rgb_opt: ?[*]const u8,
    image_size: usize,
    patch_size: usize,
    in_channels: usize,
    dst_opt: ?[*]f32,
) callconv(.c) void {
    if (image_size == 0 or patch_size == 0 or in_channels == 0) return;
    const rgb = rgb_opt orelse return;
    const dst = dst_opt orelse return;

    const grid = image_size / patch_size;
    var out_idx: usize = 0;
    for (0..grid) |gy| {
        for (0..grid) |gx| {
            for (0..patch_size) |py| {
                const y = gy * patch_size + py;
                for (0..patch_size) |px| {
                    const x = gx * patch_size + px;
                    const base = (y * image_size + x) * in_channels;
                    for (0..in_channels) |ch| {
                        dst[out_idx] = @as(f32, @floatFromInt(rgb[base + ch])) / 127.5 - 1.0;
                        out_idx += 1;
                    }
                }
            }
        }
    }
}

test "adamw and grad norm match scalar references on non-aligned sizes" {
    var w = [_]f32{ 0.5, -1.0, 2.0, 0.1, -0.3, 1.2, -0.8, 0.0, 0.25, -0.75, 1.5 };
    var w_ref = w;
    const g = [_]f32{ 0.1, -0.2, 0.3, -0.4, 0.05, -0.06, 0.07, -0.08, 0.09, -0.1, 0.11 };
    var m: [w.len]f32 = @splat(0.0);
    var m_ref = m;
    var v: [w.len]f32 = @splat(0.0);
    var v_ref = v;

    try std.testing.expectEqual(@as(u8, 1), zigma_check_finite_f32(&g, g.len));
    try std.testing.expectEqual(@as(u8, 1), zigma_check_grad_sq_finite_f32(&g, g.len));

    const b1: f32 = 0.9;
    const b2: f32 = 0.95;
    const inv_c1: f32 = 1.0 / (1.0 - b1);
    const inv_c2: f32 = 1.0 / (1.0 - b2);
    const lr: f32 = 3e-4;
    const wd: f32 = 0.01;
    const eps: f32 = 1e-8;

    zigma_adamw_step_f32(&w, &g, &m, &v, w.len, b1, 1.0 - b1, b2, 1.0 - b2, inv_c1, inv_c2, lr, wd, eps);

    for (0..w_ref.len) |idx| {
        m_ref[idx] = b1 * m_ref[idx] + (1.0 - b1) * g[idx];
        v_ref[idx] = b2 * v_ref[idx] + (1.0 - b2) * g[idx] * g[idx];
        const upd = (m_ref[idx] * inv_c1) / (@sqrt(v_ref[idx] * inv_c2) + eps) + wd * w_ref[idx];
        w_ref[idx] -= lr * upd;
        try std.testing.expectApproxEqAbs(w_ref[idx], w[idx], 1e-6);
    }

    const sq_zig = zigma_grad_norm_sq_f64(&g, g.len);
    var sq_ref: f64 = 0.0;
    for (g) |gv| {
        const d: f64 = @floatCast(gv);
        sq_ref += d * d;
    }
    try std.testing.expectApproxEqAbs(sq_ref, sq_zig, 1e-12);
}

test "gemv rmsnorm swiglu match scalar references" {
    // k=5, n=11 (tests 4-row block + remainder row + 8-lane SIMD + tail)
    const x = [_]f32{ 0.25, -0.5, 0.75, -1.0, 1.5 };
    var w: [5 * 11]f32 = undefined;
    for (&w, 0..) |*slot, idx| {
        slot.* = @as(f32, @floatFromInt(idx)) * 0.03125 - 0.7;
    }
    var out: [11]f32 = @splat(0.0);
    zigma_gemv_row_major_f32(&x, &w, 5, 11, &out);

    for (0..11) |col| {
        var ref: f32 = 0.0;
        for (0..5) |row| {
            ref += x[row] * w[row * 11 + col];
        }
        try std.testing.expectApproxEqAbs(ref, out[col], 1e-5);
    }

    const gamma: [11]f32 = @splat(1.1);
    var norm_out: [11]f32 = @splat(0.0);
    zigma_rmsnorm_f32(&out, &gamma, 1, 11, 1e-5, &norm_out);

    var sum_sq: f32 = 0.0;
    for (out) |v| sum_sq += v * v;
    const inv_rms = 1.0 / @sqrt(sum_sq / 11.0 + 1e-5);
    for (0..11) |idx| {
        try std.testing.expectApproxEqAbs(out[idx] * inv_rms * gamma[idx], norm_out[idx], 1e-5);
    }

    var swiglu_out: [11]f32 = @splat(0.0);
    zigma_swiglu_f32(&out, &gamma, 11, &swiglu_out);
    for (0..11) |idx| {
        const expected = (out[idx] / (1.0 + @exp(-out[idx]))) * gamma[idx];
        try std.testing.expectApproxEqAbs(expected, swiglu_out[idx], 1e-5);
    }
}

test "bf16 roundtrip preserves nan inf and negative zero" {
    const qnan = std.math.nan(f32);
    const snan: f32 = @bitCast(@as(u32, 0x7F80_0001));
    const vals = [_]f32{ qnan, snan, std.math.inf(f32), -std.math.inf(f32), 0.0, -0.0, 1.5, -2.25, std.math.pi };
    var bytes: [vals.len * 2]u8 = @splat(0);
    var out: [vals.len]f32 = @splat(0.0);

    zigma_pack_bf16(&vals, vals.len, &bytes);
    zigma_unpack_bf16(&bytes, vals.len, &out);

    try std.testing.expect(std.math.isNan(out[0]));
    try std.testing.expect(std.math.isNan(out[1]));
    try std.testing.expect(std.math.isPositiveInf(out[2]));
    try std.testing.expect(std.math.isNegativeInf(out[3]));
    try std.testing.expectEqual(@as(f32, 0.0), out[4]);
    try std.testing.expect(std.math.signbit(out[5]) and out[5] == 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), out[6], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -2.25), out[7], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, std.math.pi), out[8], 0.02);
}

test "fp16 roundtrip clamps boundaries rejects nan and unpacks subnormals" {
    const vals = [_]f32{
        0.0,
        -0.0,
        1.0,
        -1.5,
        65504.0,
        -65504.0,
        100_000.0,
        -90_000.0,
        0.00006103515625, // min normal f16
        0.00000005960464, // subnormal f16
        3.14159265,
    };
    var bytes: [vals.len * 2]u8 = @splat(0);
    var out: [vals.len]f32 = @splat(0.0);

    const ok = zigma_pack_fp16_le(&vals, vals.len, &bytes);
    try std.testing.expectEqual(@as(u8, 1), ok);

    zigma_unpack_fp16_le(&bytes, vals.len, &out);
    try std.testing.expectEqual(@as(f32, 0.0), out[0]);
    try std.testing.expect(std.math.signbit(out[1]) and out[1] == 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[2], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), out[3], 1e-4);
    try std.testing.expectEqual(@as(f32, 65504.0), out[4]);
    try std.testing.expectEqual(@as(f32, -65504.0), out[5]);
    try std.testing.expectEqual(@as(f32, 65504.0), out[6]); // clamped
    try std.testing.expectEqual(@as(f32, -65504.0), out[7]); // clamped
    try std.testing.expectApproxEqAbs(vals[8], out[8], 1e-7);
    try std.testing.expectApproxEqAbs(vals[9], out[9], 1e-8);
    try std.testing.expectApproxEqAbs(@as(f32, 3.140625), out[10], 1e-3);

    // Verify NaN and Inf rejection
    const nan_vals = [_]f32{ 1.0, std.math.nan(f32) };
    var nan_bytes: [4]u8 = @splat(0);
    try std.testing.expectEqual(@as(u8, 0), zigma_pack_fp16_le(&nan_vals, nan_vals.len, &nan_bytes));

    const inf_vals = [_]f32{ 1.0, std.math.inf(f32) };
    try std.testing.expectEqual(@as(u8, 0), zigma_pack_fp16_le(&inf_vals, inf_vals.len, &nan_bytes));

    const neg_inf_vals = [_]f32{ 1.0, -std.math.inf(f32) };
    try std.testing.expectEqual(@as(u8, 0), zigma_pack_fp16_le(&neg_inf_vals, neg_inf_vals.len, &nan_bytes));
}

test "hwc u8 to chw f32 matches reference" {
    const raw_rgb = [_]u8{
        0, 127, 255, // px 0
        255, 0, 128, // px 1
        64, 192, 32, // px 2
        10, 20, 30, // px 3
        40, 50, 60, // px 4
        70, 80, 90, // px 5
        100, 110, 120, // px 6
        130, 140, 150, // px 7
        160, 170, 180, // px 8 (tests remainder)
    };
    var chw: [9 * 3]f32 = @splat(0.0);
    zigma_hwc_u8_to_chw_f32(&raw_rgb, 3, 3, &chw);

    for (0..9) |p| {
        const expected_r = @as(f32, @floatFromInt(raw_rgb[p * 3])) / 127.5 - 1.0;
        const expected_g = @as(f32, @floatFromInt(raw_rgb[p * 3 + 1])) / 127.5 - 1.0;
        const expected_b = @as(f32, @floatFromInt(raw_rgb[p * 3 + 2])) / 127.5 - 1.0;

        try std.testing.expectApproxEqAbs(expected_r, chw[p], 1e-6);
        try std.testing.expectApproxEqAbs(expected_g, chw[9 + p], 1e-6);
        try std.testing.expectApproxEqAbs(expected_b, chw[18 + p], 1e-6);
    }
}
