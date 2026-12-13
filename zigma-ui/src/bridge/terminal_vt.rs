//! Lightweight VT100/ANSI screen-grid emulator for Zigma's PTY Terminal.
//!
//! Supports normal scrollback mode (with in-place `\r` progress-bar updates) and
//! full-screen alternate-buffer TUI apps (`htop`, `nvtop`, `vim`, `tmux`, `less`)
//! via `\x1b[?1049h` / `\x1b[?1049l`, cursor positioning (`H`/`f`/`A`/`B`/`C`/`D`),
//! erase commands (`J`/`K`), and SGR color attributes (`m`).

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VtCell {
    pub ch: char,
    pub sgr: String,
}

impl Default for VtCell {
    fn default() -> Self {
        Self {
            ch: ' ',
            sgr: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct VtScreen {
    pub rows: usize,
    pub cols: usize,
    grid: Vec<Vec<VtCell>>,
    cursor_row: usize,
    cursor_col: usize,
    current_sgr: String,
    pub alt_screen: bool,
    saved_main: Option<(Vec<Vec<VtCell>>, usize, usize)>,
    esc_buf: Vec<u8>,
    in_esc: bool,
}

impl VtScreen {
    pub fn new(rows: usize, cols: usize) -> Self {
        let rows = rows.max(4);
        let cols = cols.max(20);
        Self {
            rows,
            cols,
            grid: vec![vec![VtCell::default(); cols]; rows],
            cursor_row: 0,
            cursor_col: 0,
            current_sgr: String::new(),
            alt_screen: false,
            saved_main: None,
            esc_buf: Vec::with_capacity(64),
            in_esc: false,
        }
    }

    /// Feeds raw UTF-8 PTY output into the VT100 state machine.
    /// Returns any completed lines scrolled off the top in normal mode.
    pub fn feed(&mut self, text: &str) -> Vec<String> {
        let mut scrolled_out = Vec::new();
        for ch in text.chars() {
            if self.in_esc {
                self.esc_buf
                    .extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
                if self.try_finish_escape() {
                    self.in_esc = false;
                    self.esc_buf.clear();
                } else if self.esc_buf.len() > 256 {
                    self.in_esc = false;
                    self.esc_buf.clear();
                }
                continue;
            }
            match ch {
                '\x1b' => {
                    self.in_esc = true;
                    self.esc_buf.clear();
                }
                '\r' => {
                    self.cursor_col = 0;
                }
                '\n' => {
                    self.cursor_row += 1;
                    if self.cursor_row >= self.rows {
                        let top = self.render_row(0);
                        if !self.alt_screen {
                            scrolled_out.push(top);
                        }
                        self.grid.remove(0);
                        self.grid.push(vec![VtCell::default(); self.cols]);
                        self.cursor_row = self.rows - 1;
                    }
                }
                '\x08' => {
                    self.cursor_col = self.cursor_col.saturating_sub(1);
                }
                '\t' => {
                    let next_tab = ((self.cursor_col / 8) + 1) * 8;
                    self.cursor_col = next_tab.min(self.cols - 1);
                }
                '\x07' => {} // BEL
                c if !c.is_control() => {
                    if self.cursor_col >= self.cols {
                        self.cursor_col = 0;
                        self.cursor_row += 1;
                        if self.cursor_row >= self.rows {
                            let top = self.render_row(0);
                            if !self.alt_screen {
                                scrolled_out.push(top);
                            }
                            self.grid.remove(0);
                            self.grid.push(vec![VtCell::default(); self.cols]);
                            self.cursor_row = self.rows - 1;
                        }
                    }
                    self.grid[self.cursor_row][self.cursor_col] = VtCell {
                        ch: c,
                        sgr: self.current_sgr.clone(),
                    };
                    self.cursor_col += 1;
                }
                _ => {}
            }
        }
        scrolled_out
    }

    fn try_finish_escape(&mut self) -> bool {
        if self.esc_buf.is_empty() {
            return false;
        }
        match self.esc_buf[0] {
            b'[' => {
                // CSI: wait for final byte 0x40..=0x7E
                if self.esc_buf.len() < 2 {
                    return false;
                }
                let last = *self.esc_buf.last().unwrap_or(&0);
                if !(0x40..=0x7e).contains(&last) {
                    return false;
                }
                let seq =
                    String::from_utf8_lossy(&self.esc_buf[1..self.esc_buf.len() - 1]).to_string();
                self.handle_csi(&seq, last as char);
                true
            }
            b']' => {
                // OSC: terminated by BEL (0x07) or ST (\x1b\\)
                let len = self.esc_buf.len();
                self.esc_buf[len - 1] == 0x07
                    || (len >= 2 && self.esc_buf[len - 2] == 0x1b && self.esc_buf[len - 1] == b'\\')
            }
            b'(' | b')' => self.esc_buf.len() >= 2,
            _ => true,
        }
    }

    fn handle_csi(&mut self, params: &str, cmd: char) {
        if let Some(priv_params) = params.strip_prefix('?') {
            match (priv_params, cmd) {
                ("1049", 'h') | ("47", 'h') | ("1047", 'h') => {
                    if !self.alt_screen {
                        self.saved_main =
                            Some((self.grid.clone(), self.cursor_row, self.cursor_col));
                        self.grid = vec![vec![VtCell::default(); self.cols]; self.rows];
                        self.cursor_row = 0;
                        self.cursor_col = 0;
                        self.alt_screen = true;
                    }
                }
                ("1049", 'l') | ("47", 'l') | ("1047", 'l') => {
                    if self.alt_screen {
                        if let Some((main_grid, r, c)) = self.saved_main.take() {
                            self.grid = main_grid;
                            self.cursor_row = r.min(self.rows - 1);
                            self.cursor_col = c.min(self.cols - 1);
                        }
                        self.alt_screen = false;
                    }
                }
                _ => {}
            }
            return;
        }

        let nums: Vec<usize> = params
            .split(';')
            .map(|s| s.trim().parse::<usize>().unwrap_or(0))
            .collect();
        let p0 = nums.first().copied().unwrap_or(0);
        let p1 = nums.get(1).copied().unwrap_or(0);

        match cmd {
            'm' => {
                if params.is_empty() || params == "0" {
                    self.current_sgr.clear();
                } else {
                    self.current_sgr = format!("\x1b[{params}m");
                }
            }
            'H' | 'f' => {
                let row = p0.saturating_sub(1).min(self.rows - 1);
                let col = p1.saturating_sub(1).min(self.cols - 1);
                self.cursor_row = row;
                self.cursor_col = col;
            }
            'A' => {
                self.cursor_row = self.cursor_row.saturating_sub(p0.max(1));
            }
            'B' => {
                self.cursor_row = (self.cursor_row + p0.max(1)).min(self.rows - 1);
            }
            'C' => {
                self.cursor_col = (self.cursor_col + p0.max(1)).min(self.cols - 1);
            }
            'D' => {
                self.cursor_col = self.cursor_col.saturating_sub(p0.max(1));
            }
            'J' => match p0 {
                2 | 3 => {
                    self.grid = vec![vec![VtCell::default(); self.cols]; self.rows];
                }
                0 => {
                    for c in self.cursor_col..self.cols {
                        self.grid[self.cursor_row][c] = VtCell::default();
                    }
                    for r in (self.cursor_row + 1)..self.rows {
                        self.grid[r] = vec![VtCell::default(); self.cols];
                    }
                }
                _ => {}
            },
            'K' => match p0 {
                0 => {
                    for c in self.cursor_col..self.cols {
                        self.grid[self.cursor_row][c] = VtCell::default();
                    }
                }
                1 => {
                    for c in 0..=self.cursor_col.min(self.cols - 1) {
                        self.grid[self.cursor_row][c] = VtCell::default();
                    }
                }
                2 => {
                    self.grid[self.cursor_row] = vec![VtCell::default(); self.cols];
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// Renders a single row into an ANSI-encoded string (trimmed of trailing spaces).
    pub fn render_row(&self, row_idx: usize) -> String {
        let Some(row) = self.grid.get(row_idx) else {
            return String::new();
        };
        let mut last_non_space = 0usize;
        for (i, cell) in row.iter().enumerate() {
            if cell.ch != ' ' || !cell.sgr.is_empty() {
                last_non_space = i + 1;
            }
        }
        let mut out = String::with_capacity(last_non_space + 16);
        let mut active_sgr = "";
        for cell in row.iter().take(last_non_space) {
            if cell.sgr.as_str() != active_sgr {
                if cell.sgr.is_empty() {
                    out.push_str("\x1b[0m");
                } else {
                    out.push_str(&cell.sgr);
                }
                active_sgr = cell.sgr.as_str();
            }
            out.push(cell.ch);
        }
        if !active_sgr.is_empty() {
            out.push_str("\x1b[0m");
        }
        out
    }

    /// Renders all rows of the active screen buffer for live full-screen TUI display.
    pub fn snapshot_lines(&self) -> Vec<String> {
        (0..self.rows).map(|r| self.render_row(r)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vt_screen_handles_alt_screen_cursor_positioning_and_colors() {
        let mut vt = VtScreen::new(8, 40);
        vt.feed("\x1b[?1049h\x1b[2J\x1b[2;5H\x1b[32mCPU 42%\x1b[0m");
        assert!(vt.alt_screen);
        let snap = vt.snapshot_lines();
        assert_eq!(snap.len(), 8);
        assert!(snap[1].contains("CPU 42%"));
        assert!(snap[1].contains("\x1b[32m"));

        vt.feed("\x1b[?1049l");
        assert!(!vt.alt_screen);
    }

    #[test]
    fn vt_screen_overwrites_progress_bar_with_carriage_return() {
        let mut vt = VtScreen::new(6, 40);
        vt.feed("Downloading 10%\rDownloading 100%");
        assert_eq!(vt.render_row(0), "Downloading 100%");
    }
}
