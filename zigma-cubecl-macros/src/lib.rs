use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, parse_quote, FnArg, ItemFn, Pat};

/// The `#[cube]` and `#[cube(launch)]` procedural macro.
///
/// Implements CubeCL's two-step compilation model:
/// 1. Parsing: Parses the Rust function structure and signature using `syn`.
///    Detects `#[comptime]` parameters, tensor references, and kernel specifications.
/// 2. Expansion: Generates an executable Rust function that constructs the
///    Dynamic Intermediate Representation (Dynamic IR) at runtime when executed,
///    paired with a companion launch module for polymorphic backend compilation.
#[proc_macro_attribute]
pub fn cube(args: TokenStream, input: TokenStream) -> TokenStream {
    let args_str = args.to_string();
    let has_launch = args_str.contains("launch");

    let input_fn = parse_macro_input!(input as ItemFn);
    let fn_vis = &input_fn.vis;
    let fn_sig = &input_fn.sig;
    let fn_name = &fn_sig.ident;
    let fn_name_str = fn_name.to_string();
    let fn_block = &input_fn.block;
    let fn_generics = &fn_sig.generics;

    // Scan parameters for #[comptime] and tensor annotations
    let mut clean_inputs = Vec::new();
    let mut comptime_params = Vec::new();
    let mut has_builder_arg = false;

    for arg in &fn_sig.inputs {
        match arg {
            FnArg::Receiver(_) => {
                clean_inputs.push(arg.clone());
            }
            FnArg::Typed(pat_type) => {
                let mut is_comptime = false;
                let mut filtered_attrs = Vec::new();

                for attr in &pat_type.attrs {
                    if attr.path().is_ident("comptime") {
                        is_comptime = true;
                    } else {
                        filtered_attrs.push(attr.clone());
                    }
                }

                let param_ident = match &*pat_type.pat {
                    Pat::Ident(pat_ident) => pat_ident.ident.clone(),
                    _ => quote::format_ident!("_arg"),
                };
                let param_ty = &pat_type.ty;

                if param_ident == "builder" {
                    has_builder_arg = true;
                }

                let mut clean_pat = pat_type.clone();
                clean_pat.attrs = filtered_attrs;
                clean_inputs.push(FnArg::Typed(clean_pat));

                if is_comptime {
                    comptime_params.push((param_ident, param_ty.clone()));
                }
            }
        }
    }

    // If builder argument is not explicitly declared, inject it as the first parameter
    if !has_builder_arg {
        let builder_arg: FnArg =
            parse_quote!(builder: &mut ::zigma_core::compute::cubecl::builder::KernelBuilder);
        clean_inputs.insert(0, builder_arg);
    }

    let comptime_arg_decls: Vec<_> = comptime_params
        .iter()
        .map(|(ident, ty)| quote! { #ident: #ty })
        .collect();

    let comptime_params_idents: Vec<_> = comptime_params.iter().map(|(id, _)| id).collect();

    let comptime_registrations: Vec<_> = comptime_params
        .iter()
        .map(|(ident, _)| {
            let ident_str = ident.to_string();
            quote! {
                builder.register_comptime(#ident_str, #ident.to_string());
            }
        })
        .collect();

    // The transformed function taking builder and parameters
    let mut transformed_fn = input_fn.clone();
    transformed_fn.sig.inputs = clean_inputs.into_iter().collect();

    let stmts = &fn_block.stmts;
    transformed_fn.block = parse_quote!({
        #(#comptime_registrations)*
        builder.set_kernel_name(#fn_name_str);
        #(#stmts)*
    });

    // If #[cube(launch)] is specified, generate the companion launcher module
    let launch_module = if has_launch {
        quote! {
            #[allow(non_snake_case)]
            #fn_vis mod #fn_name {
                use super::*;

                /// Build the unspecialized dynamic KernelIR at runtime.
                pub fn build_ir #fn_generics(
                    #(#comptime_arg_decls),*
                ) -> ::zigma_core::compute::cubecl::ir::KernelIR {
                    let mut builder = ::zigma_core::compute::cubecl::builder::KernelBuilder::new(#fn_name_str);
                    super::#fn_name(&mut builder, #(#comptime_params_idents),*);
                    builder.build()
                }

                /// Specialize and compile this kernel to CUDA PTX assembly.
                pub fn compile_ptx #fn_generics(
                    target: ::zigma_core::compute::cubecl::backends::cuda::CudaPtxTarget,
                    vectorization: ::zigma_core::compute::cubecl::ir::VectorWidth,
                    #(#comptime_arg_decls),*
                ) -> Result<::zigma_core::compute::cubecl::pipeline::CompiledKernel, ::zigma_core::compute::cubecl::pipeline::CubeError> {
                    let ir = build_ir(#(#comptime_params_idents),*);
                    let pipeline = ::zigma_core::compute::cubecl::pipeline::CubeComputePipeline::cuda_with_target(target);
                    pipeline.compile_with_vectorization(&ir, vectorization)
                }

                /// Specialize and compile this kernel to Vulkan SPIR-V binary and assembly.
                pub fn compile_spirv #fn_generics(
                    target: ::zigma_core::compute::cubecl::backends::vulkan::VulkanSpirvTarget,
                    vectorization: ::zigma_core::compute::cubecl::ir::VectorWidth,
                    #(#comptime_arg_decls),*
                ) -> Result<::zigma_core::compute::cubecl::pipeline::CompiledKernel, ::zigma_core::compute::cubecl::pipeline::CubeError> {
                    let ir = build_ir(#(#comptime_params_idents),*);
                    let pipeline = ::zigma_core::compute::cubecl::pipeline::CubeComputePipeline::vulkan_with_target(target);
                    pipeline.compile_with_vectorization(&ir, vectorization)
                }

                /// Polymorphically compile to both CUDA PTX and Vulkan SPIR-V.
                pub fn compile_polymorphic #fn_generics(
                    vectorization: ::zigma_core::compute::cubecl::ir::VectorWidth,
                    #(#comptime_arg_decls),*
                ) -> Result<(::zigma_core::compute::cubecl::pipeline::CompiledKernel, ::zigma_core::compute::cubecl::pipeline::CompiledKernel), ::zigma_core::compute::cubecl::pipeline::CubeError> {
                    let ptx = compile_ptx(
                        ::zigma_core::compute::cubecl::backends::cuda::CudaPtxTarget::sm_80(),
                        vectorization,
                        #(#comptime_params_idents),*
                    )?;
                    let spirv = compile_spirv(
                        ::zigma_core::compute::cubecl::backends::vulkan::VulkanSpirvTarget::vulkan_1_3(),
                        vectorization,
                        #(#comptime_params_idents),*
                    )?;
                    Ok((ptx, spirv))
                }

                /// Launch kernel through compute pipeline with verified configuration.
                pub fn launch #fn_generics(
                    pipeline: &::zigma_core::compute::cubecl::pipeline::CubeComputePipeline,
                    config: &::zigma_core::compute::cubecl::pipeline::LaunchConfig,
                    vectorization: ::zigma_core::compute::cubecl::ir::VectorWidth,
                    #(#comptime_arg_decls),*
                ) -> Result<::zigma_core::compute::cubecl::pipeline::LaunchReceipt, ::zigma_core::compute::cubecl::pipeline::CubeError> {
                    let ir = build_ir(#(#comptime_params_idents),*);
                    let kernel = pipeline.compile_with_vectorization(&ir, vectorization)?;
                    pipeline.launch(&kernel, config)
                }
            }
        }
    } else {
        quote! {}
    };

    let expanded = quote! {
        #transformed_fn

        #launch_module
    };

    TokenStream::from(expanded)
}
