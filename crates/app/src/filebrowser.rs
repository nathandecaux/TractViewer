//! Built-in file dialog (open several files / save one), with no system dependency.
//!
//! Modal window: places on the left (home, usual folders, recent folders, drives), the folder as
//! a clickable path, a sortable list (name, size, date). Mouse: click selects, Ctrl+click adds,
//! Shift+click selects a range, double click opens. Keyboard: arrows, Enter, Backspace (parent
//! folder), Ctrl+A, Ctrl+L (type a path), Ctrl+H (hidden files), Escape; typing filters the list.

use crate::ui::{self, Icon};
use eframe::egui::{self, Align2, Color32, FontId, Key, Rect, Sense, Stroke, Vec2};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub enum Mode {
    Open,
    Save { default_name: String, ext: &'static str },
}

pub enum Outcome {
    None,
    Cancel,
    Open(Vec<PathBuf>),
    Save(PathBuf),
}

struct Entry {
    name: String,
    is_dir: bool,
    size: u64,
    modified: Option<SystemTime>,
    /// a format TractViewer reads (open) or of the saved type (save)
    matches: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum SortBy {
    Name,
    Size,
    Modified,
}

pub struct FileBrowser {
    pub mode: Mode,
    pub dir: PathBuf,
    entries: Vec<Entry>,
    /// indices into `entries` of the rows shown (filter, hidden files, type), in order
    visible: Vec<usize>,
    selected: HashSet<String>,
    /// row (index into `visible`) of the keyboard cursor and of the Shift+click anchor
    cursor: Option<usize>,
    anchor: Option<usize>,
    filter: String,
    show_all: bool,
    show_hidden: bool,
    sort: SortBy,
    descending: bool,
    editing_path: bool,
    path_text: String,
    name_text: String,
    error: Option<String>,
    confirm_overwrite: Option<PathBuf>,
    recent: Vec<PathBuf>,
    first_frame: bool,
    scroll_to_cursor: bool,
    /// Enter / Escape already used by a text field this frame (not again by the list or the dialog)
    key_used: bool,
}

const ROW_H: f32 = 24.0;

impl FileBrowser {
    pub fn new(mode: Mode, dir: PathBuf) -> Self {
        let name_text = match &mode {
            Mode::Save { default_name, .. } => default_name.clone(),
            _ => String::new(),
        };
        let mut b = FileBrowser {
            mode,
            dir: PathBuf::new(),
            entries: Vec::new(),
            visible: Vec::new(),
            selected: HashSet::new(),
            cursor: None,
            anchor: None,
            filter: String::new(),
            show_all: false,
            show_hidden: false,
            sort: SortBy::Name,
            descending: false,
            editing_path: false,
            path_text: String::new(),
            name_text,
            error: None,
            confirm_overwrite: None,
            recent: Vec::new(),
            first_frame: true,
            scroll_to_cursor: false,
            key_used: false,
        };
        // a folder that cannot be read: the home folder, then the root
        if !b.go(dir) {
            let err = b.error.take();
            if !home().is_some_and(|h| b.go(h)) {
                b.go(PathBuf::from("/"));
            }
            b.error = err;
        }
        b
    }

    /// Folders listed under "Recent" (most recent first).
    pub fn with_recent(mut self, recent: &[PathBuf]) -> Self {
        self.recent = recent.iter().filter(|p| p.is_dir()).take(6).cloned().collect();
        self
    }

    /// Show `dir`; false (and an error message) if it cannot be read, keeping the current one.
    fn go(&mut self, dir: PathBuf) -> bool {
        let dir = std::fs::canonicalize(&dir).map(strip_verbatim).unwrap_or(dir);
        match std::fs::read_dir(&dir) {
            Ok(rd) => {
                let previous = std::mem::replace(&mut self.dir, dir.clone());
                self.entries = rd.flatten().filter_map(|e| self.entry(&e)).collect();
                self.selected.clear();
                self.filter.clear();
                self.error = None;
                self.confirm_overwrite = None;
                self.path_text = dir.display().to_string();
                self.sort_entries();
                // coming back up: put the cursor on the folder we come from
                self.cursor = previous
                    .strip_prefix(&dir)
                    .ok()
                    .and_then(|rest| rest.components().next())
                    .and_then(|c| {
                        let name = c.as_os_str().to_string_lossy();
                        self.visible.iter().position(|&i| self.entries[i].name == name)
                    });
                self.anchor = self.cursor;
                self.scroll_to_cursor = true;
                true
            }
            Err(e) => {
                self.error = Some(format!("{}: {}", dir.display(), e));
                false
            }
        }
    }

    fn entry(&self, e: &std::fs::DirEntry) -> Option<Entry> {
        let name = e.file_name().to_string_lossy().to_string();
        // follow links; a broken link is shown with what is known of it
        let md = std::fs::metadata(e.path()).or_else(|_| e.metadata()).ok()?;
        let is_dir = md.is_dir();
        let matches = !is_dir
            && match &self.mode {
                Mode::Open => crate::io::is_supported(&name),
                Mode::Save { ext, .. } => name.to_ascii_lowercase().ends_with(ext),
            };
        Some(Entry { name, is_dir, size: if is_dir { 0 } else { md.len() }, modified: md.modified().ok(), matches })
    }

    fn sort_entries(&mut self) {
        let (sort, desc) = (self.sort, self.descending);
        self.entries.sort_by(|a, b| {
            let o = match sort {
                SortBy::Name => natural_cmp(&a.name, &b.name),
                SortBy::Size => a.size.cmp(&b.size).then_with(|| natural_cmp(&a.name, &b.name)),
                SortBy::Modified => a.modified.cmp(&b.modified).then_with(|| natural_cmp(&a.name, &b.name)),
            };
            // folders first, whatever the order
            b.is_dir.cmp(&a.is_dir).then(if desc { o.reverse() } else { o })
        });
        // entry indices changed: the callers put the cursor back by name
        self.cursor = None;
        self.anchor = None;
        self.apply_filter();
    }

    fn apply_filter(&mut self) {
        // the cursor stays on the same entry when it is still shown
        let cursor_entry = self.cursor.and_then(|c| self.visible.get(c).copied());
        let f = self.filter.to_lowercase();
        self.visible = (0..self.entries.len())
            .filter(|&i| {
                let e = &self.entries[i];
                (self.show_hidden || !e.name.starts_with('.'))
                    && (e.is_dir || e.matches || self.show_all)
                    && (f.is_empty() || e.name.to_lowercase().contains(&f))
            })
            .collect();
        let names: HashSet<&str> = self.visible.iter().map(|&i| self.entries[i].name.as_str()).collect();
        self.selected.retain(|n| names.contains(n.as_str()));
        if let Some(i) = cursor_entry {
            self.cursor = self.visible.iter().position(|&v| v == i).or(self.cursor);
            self.anchor = self.cursor;
        }
        if self.cursor.is_some_and(|c| c >= self.visible.len()) || (self.cursor.is_none() && !f.is_empty()) {
            self.cursor = (!self.visible.is_empty()).then_some(0);
        }
    }

    fn row(&self, r: usize) -> &Entry {
        &self.entries[self.visible[r]]
    }

    fn row_of(&self, name: &str) -> Option<usize> {
        self.visible.iter().position(|&i| self.entries[i].name == name)
    }

    fn cursor_name(&self) -> Option<String> {
        self.cursor.filter(|&c| c < self.visible.len()).map(|c| self.row(c).name.clone())
    }

    /// Click (or arrow key) on a row, with the modifiers of the selection.
    fn select(&mut self, r: usize, toggle: bool, range: bool) {
        let e = self.row(r);
        let (name, is_dir) = (e.name.clone(), e.is_dir);
        if let Mode::Save { .. } = self.mode {
            if !is_dir {
                self.name_text = name.clone();
            }
            self.selected = HashSet::from([name]);
        } else if range && let Some(a) = self.anchor.filter(|&a| a < self.visible.len()) {
            let (lo, hi) = (a.min(r), a.max(r));
            if !toggle {
                self.selected.clear();
            }
            for k in lo..=hi {
                if !self.row(k).is_dir {
                    self.selected.insert(self.row(k).name.clone());
                }
            }
        } else if toggle && !is_dir {
            if !self.selected.remove(&name) {
                self.selected.insert(name);
            }
            let files: HashSet<String> = self.visible.iter().map(|&i| &self.entries[i]).filter(|e| !e.is_dir).map(|e| e.name.clone()).collect();
            self.selected.retain(|n| files.contains(n));
            self.anchor = Some(r);
        } else {
            self.selected = HashSet::from([name]);
            self.anchor = Some(r);
        }
        self.cursor = Some(r);
    }

    /// Double click or Enter on a row.
    fn activate(&mut self, r: usize) -> Outcome {
        let e = self.row(r);
        if e.is_dir {
            let d = self.dir.join(&e.name);
            self.go(d);
            return Outcome::None;
        }
        match self.mode {
            Mode::Open => {
                let mut files = self.selected_files();
                if !files.contains(&self.dir.join(&e.name)) {
                    files = vec![self.dir.join(&e.name)];
                }
                Outcome::Open(files)
            }
            Mode::Save { .. } => {
                self.name_text = e.name.clone();
                self.confirm_save()
            }
        }
    }

    fn selected_files(&self) -> Vec<PathBuf> {
        // in the order of the list
        self.visible
            .iter()
            .map(|&i| &self.entries[i])
            .filter(|e| !e.is_dir && self.selected.contains(&e.name))
            .map(|e| self.dir.join(&e.name))
            .collect()
    }

    /// The Open / Save button (or Enter).
    fn confirm(&mut self) -> Outcome {
        match self.mode {
            Mode::Open => {
                let files = self.selected_files();
                if !files.is_empty() {
                    return Outcome::Open(files);
                }
                // a folder selected: enter it
                if let Some(r) = self.cursor.filter(|&c| c < self.visible.len() && self.row(c).is_dir) {
                    return self.activate(r);
                }
                Outcome::None
            }
            Mode::Save { .. } => self.confirm_save(),
        }
    }

    fn confirm_save(&mut self) -> Outcome {
        let Mode::Save { ext, .. } = self.mode else { return Outcome::None };
        let typed = self.name_text.trim();
        if typed.is_empty() {
            return Outcome::None;
        }
        // a name with a folder (absolute, ~/..., or relative to the current folder)
        let mut path = expand_home(typed);
        if path.is_relative() {
            path = self.dir.join(path);
        }
        if path.is_dir() {
            self.name_text.clear();
            self.go(path);
            return Outcome::None;
        }
        if !path.to_string_lossy().to_ascii_lowercase().ends_with(ext) {
            let mut s = path.into_os_string();
            s.push(ext);
            path = PathBuf::from(s);
        }
        match path.parent() {
            Some(p) if !p.as_os_str().is_empty() && !p.is_dir() => {
                self.error = Some(format!("folder not found: {}", p.display()));
                Outcome::None
            }
            _ if path.exists() && self.confirm_overwrite.as_ref() != Some(&path) => {
                self.confirm_overwrite = Some(path);
                Outcome::None
            }
            _ => Outcome::Save(path),
        }
    }

    fn submit_path(&mut self) -> Outcome {
        let p = expand_home(self.path_text.trim());
        let p = if p.is_relative() { self.dir.join(p) } else { p };
        if p.is_dir() {
            self.editing_path = false;
            self.go(p);
        } else if p.is_file() {
            self.editing_path = false;
            match self.mode {
                Mode::Open => return Outcome::Open(vec![p]),
                Mode::Save { .. } => {
                    if let Some(d) = p.parent() {
                        self.go(d.to_path_buf());
                    }
                    self.name_text = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                }
            }
        } else if matches!(self.mode, Mode::Save { .. }) && p.parent().is_some_and(|d| d.is_dir()) {
            // a new file name in an existing folder
            self.editing_path = false;
            self.go(p.parent().unwrap().to_path_buf());
            self.name_text = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        } else {
            self.error = Some(format!("not found: {}", p.display()));
        }
        Outcome::None
    }

    pub fn ui(&mut self, ctx: &egui::Context) -> Outcome {
        let mut out = Outcome::None;
        self.key_used = false;
        let screen = ctx.content_rect().size();
        let size = Vec2::new((screen.x - 32.0).clamp(300.0, 860.0), (screen.y - 48.0).clamp(260.0, 560.0));
        let modal = egui::Modal::new(egui::Id::unique("tractviewer_file_dialog")).show(ctx, |ui| {
            ui.set_width(size.x);
            ui.set_height(size.y);
            let p = ui::palette(ui);
            // header
            ui.horizontal(|ui| {
                let title = match self.mode {
                    Mode::Open => "Open files",
                    Mode::Save { .. } => "Save as",
                };
                ui.label(egui::RichText::new(title).size(15.0).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui::icon_button(ui, Icon::Close, "Cancel (Esc)").clicked() {
                        out = Outcome::Cancel;
                    }
                });
            });
            ui.add_space(4.0);
            if let o @ Outcome::Open(_) = self.path_row(ui) {
                out = o;
            }
            if let Some(e) = self.error.clone() {
                ui.horizontal(|ui| {
                    ui.colored_label(p.danger, e);
                    if ui.small_button("✕").clicked() {
                        self.error = None;
                    }
                });
            }
            ui.add_space(4.0);
            let footer_h = 34.0 + if self.confirm_overwrite.is_some() { 34.0 } else { 0.0 };
            let body_h = (ui.available_height() - footer_h - 12.0).max(80.0);
            ui.horizontal_top(|ui| {
                if size.x >= 560.0 {
                    ui.allocate_ui_with_layout(Vec2::new(150.0, body_h), egui::Layout::top_down_justified(egui::Align::Min), |ui| {
                        ui.set_min_size(Vec2::new(150.0, body_h));
                        self.places(ui);
                    });
                    let x = ui.cursor().min.x;
                    ui.painter().vline(x, ui.cursor().min.y..=ui.cursor().min.y + body_h, Stroke::new(1.0, p.border));
                    ui.add_space(6.0);
                }
                ui.allocate_ui_with_layout(Vec2::new(ui.available_width(), body_h), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_min_size(Vec2::new(ui.available_width(), body_h));
                    let o = self.list(ui);
                    if !matches!(o, Outcome::None) {
                        out = o;
                    }
                });
            });
            ui.add_space(6.0);
            let o = self.footer(ui);
            if !matches!(o, Outcome::None) {
                out = o;
            }
        });
        if matches!(out, Outcome::None) {
            let o = self.keys(ctx);
            if !matches!(o, Outcome::None) {
                out = o;
            }
        }
        // Escape (when no text field used it) cancels; a click outside the dialog does not.
        // Read before should_close(), which consumes the key.
        let escape = ctx.input(|i| i.key_pressed(Key::Escape));
        if modal.should_close() && matches!(out, Outcome::None) && !self.key_used {
            if self.editing_path {
                self.editing_path = false;
                self.path_text = self.dir.display().to_string();
            } else if self.confirm_overwrite.is_some() {
                self.confirm_overwrite = None;
            } else if escape {
                out = Outcome::Cancel;
            }
        }
        self.first_frame = false;
        out
    }

    /// Up button, clickable path (or a text field: Ctrl+L / click on the free space), filter.
    fn path_row(&mut self, ui: &mut egui::Ui) -> Outcome {
        let mut out = Outcome::None;
        let p = ui::palette(ui);
        ui.horizontal(|ui| {
            let up = ui::icon_button(ui, Icon::Up, "Parent folder (Backspace)");
            if up.clicked()
                && let Some(parent) = self.dir.parent()
            {
                self.go(parent.to_path_buf());
            }
            let filter_w = 170.0;
            let path_w = (ui.available_width() - filter_w - 12.0).max(80.0);
            if self.editing_path {
                let r = ui.add(
                    egui::TextEdit::singleline(&mut self.path_text)
                        .desired_width(path_w)
                        .hint_text("Folder or file path (~ for home)"),
                );
                if self.first_frame || !r.has_focus() && !r.lost_focus() {
                    r.request_focus();
                }
                if r.lost_focus() {
                    self.key_used = true;
                    if ui.input(|i| i.key_pressed(Key::Enter)) {
                        out = self.submit_path();
                    } else {
                        self.editing_path = false;
                        self.path_text = self.dir.display().to_string();
                    }
                }
            } else {
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(path_w, 26.0), Sense::click());
                ui.painter().rect(rect, 6.0, p.input, Stroke::new(1.0, p.border), egui::StrokeKind::Inside);
                let mut child = ui.new_child(egui::UiBuilder::new().max_rect(rect.shrink2(Vec2::new(4.0, 1.0))).layout(egui::Layout::left_to_right(egui::Align::Center)));
                egui::ScrollArea::horizontal()
                    .id_salt("fb_crumbs")
                    .stick_to_right(true)
                    .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden)
                    .show(&mut child, |ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let crumbs = crumbs(&self.dir);
                        let n = crumbs.len();
                        for (k, (label, path)) in crumbs.into_iter().enumerate() {
                            if k > 0 {
                                ui.label(egui::RichText::new(" › ").color(p.muted));
                            }
                            let text = egui::RichText::new(label).color(if k + 1 == n { p.text } else { p.muted });
                            let b = ui.add(egui::Button::new(if k + 1 == n { text.strong() } else { text }).frame(false));
                            if b.clicked() && path != self.dir {
                                self.go(path);
                            }
                        }
                    });
                if resp.on_hover_text("Click to type a path (Ctrl+L)").clicked() {
                    self.editing_path = true;
                }
            }
            let f = ui.add(egui::TextEdit::singleline(&mut self.filter).id(egui::Id::unique("fb_filter")).desired_width(filter_w).hint_text("Filter"));
            if f.changed() {
                self.apply_filter();
            }
            // Escape in the filter clears it (and keeps the dialog open)
            if f.lost_focus() && ui.input(|i| i.key_pressed(Key::Escape)) {
                self.key_used = true;
                self.filter.clear();
                self.apply_filter();
            }
        });
        out
    }

    fn places(&mut self, ui: &mut egui::Ui) {
        let p = ui::palette(ui);
        egui::ScrollArea::vertical().id_salt("fb_places").auto_shrink([false, false]).show(ui, |ui| {
            for (title, list) in [("PLACES", places()), ("RECENT", self.recent.iter().map(|d| (dir_label(d), d.clone())).collect())] {
                if list.is_empty() {
                    continue;
                }
                ui.add_space(2.0);
                ui.label(egui::RichText::new(title).size(10.5).color(p.muted));
                for (label, path) in list {
                    let current = path == self.dir;
                    let (rect, r) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 24.0), Sense::click());
                    let fill = if current { p.accent_soft } else if r.hovered() { p.bg } else { Color32::TRANSPARENT };
                    ui.painter().rect_filled(rect, 4.0, fill);
                    let icon = Rect::from_center_size(rect.left_center() + Vec2::new(12.0, 0.0), Vec2::splat(13.0));
                    ui::paint_icon(ui.painter(), icon, Icon::Folder, if current { p.accent } else { p.muted });
                    let g = elided(ui.painter(), &label, FontId::proportional(12.5), p.text, rect.width() - 30.0);
                    ui.painter().galley(rect.left_center() + Vec2::new(26.0, -g.size().y / 2.0), g, p.text);
                    if r.on_hover_text(path.display().to_string()).clicked() && !current {
                        self.go(path);
                    }
                }
                ui.add_space(6.0);
            }
        });
    }

    fn list(&mut self, ui: &mut egui::Ui) -> Outcome {
        let mut out = Outcome::None;
        let p = ui::palette(ui);
        let w = ui.available_width();
        let (size_w, date_w) = if w > 460.0 { (80.0, 120.0) } else { (70.0, 0.0) };
        let name_w = w - size_w - date_w - 12.0;
        // header: click to sort, again to reverse
        let (hrect, _) = ui.allocate_exact_size(Vec2::new(w, 22.0), Sense::hover());
        let cols = [
            (SortBy::Name, "Name", Rect::from_min_size(hrect.min + Vec2::new(28.0, 0.0), Vec2::new(name_w - 28.0, 22.0)), Align2::LEFT_CENTER),
            (SortBy::Size, "Size", Rect::from_min_size(hrect.min + Vec2::new(name_w, 0.0), Vec2::new(size_w, 22.0)), Align2::RIGHT_CENTER),
            (SortBy::Modified, "Modified", Rect::from_min_size(hrect.min + Vec2::new(name_w + size_w + 12.0, 0.0), Vec2::new(date_w, 22.0)), Align2::LEFT_CENTER),
        ];
        for (by, label, rect, align) in cols {
            if rect.width() <= 0.0 {
                continue;
            }
            let r = ui.interact(rect, ui.scope_id().with(label), Sense::click());
            let color = if r.hovered() || self.sort == by { p.text } else { p.muted };
            let right = align == Align2::RIGHT_CENTER;
            // the sort arrow is drawn (the UI font has no triangles), before a right-aligned label
            let pos = if right && self.sort == by { rect.right_center() - Vec2::new(12.0, 0.0) } else if right { rect.right_center() } else { rect.left_center() };
            let text_rect = ui.painter().text(pos, align, label, FontId::proportional(11.5), color);
            if self.sort == by {
                let c = if right { rect.right_center() - Vec2::new(4.0, 0.0) } else { text_rect.right_center() + Vec2::new(8.0, 0.0) };
                // pointing down when descending, up when ascending (screen y goes down)
                let dy = if self.descending { 1.0 } else { -1.0 };
                let (tip, base) = (c + Vec2::new(0.0, dy * 2.5), c - Vec2::new(0.0, dy * 1.5));
                ui.painter().add(egui::Shape::convex_polygon(vec![tip, base + Vec2::new(3.5, 0.0), base - Vec2::new(3.5, 0.0)], color, Stroke::NONE));
            }
            if r.clicked() {
                if self.sort == by {
                    self.descending = !self.descending;
                } else {
                    self.sort = by;
                    self.descending = by != SortBy::Name; // largest / newest first
                }
                let cur = self.cursor_name();
                self.sort_entries();
                self.cursor = cur.and_then(|n| self.row_of(&n));
            }
        }
        ui.painter().hline(hrect.x_range(), hrect.bottom(), Stroke::new(1.0, p.border));
        if self.visible.is_empty() {
            let msg = if !self.filter.is_empty() {
                "No name contains this filter."
            } else if self.entries.iter().any(|e| !e.is_dir) && !self.show_all {
                "No file TractViewer can open here (see “All files”)."
            } else {
                "Empty folder."
            };
            ui.add_space(20.0);
            ui.vertical_centered(|ui| ui.label(egui::RichText::new(msg).color(p.muted)));
            return out;
        }
        let scroll_to = self.scroll_to_cursor.then_some(self.cursor).flatten();
        self.scroll_to_cursor = false;
        let n = self.visible.len();
        let mut clicked: Option<(usize, bool, bool)> = None;
        let mut activated: Option<usize> = None;
        let mut area = egui::ScrollArea::vertical().id_salt(("fb_list", &self.dir)).auto_shrink([false, false]);
        if let Some(c) = scroll_to {
            // keep the cursor row in view
            let view_h = ui.available_height();
            let y = c as f32 * ROW_H;
            let off = ui.ctx().data(|d| d.get_temp::<f32>(egui::Id::unique("fb_scroll"))).unwrap_or(0.0);
            if y < off || y + ROW_H > off + view_h {
                area = area.vertical_scroll_offset((y - view_h / 2.0).max(0.0));
            }
        }
        let shown = area.show_rows(ui, ROW_H, n, |ui, range| {
            for r in range {
                let e = &self.entries[self.visible[r]];
                let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, ROW_H), Sense::click());
                let sel = self.selected.contains(&e.name);
                let fill = if sel {
                    p.accent_soft
                } else if resp.hovered() {
                    p.bg
                } else {
                    Color32::TRANSPARENT
                };
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 4.0, fill);
                if self.cursor == Some(r) {
                    painter.rect_stroke(rect.shrink(0.5), 4.0, Stroke::new(1.0, p.accent.gamma_multiply(0.6)), egui::StrokeKind::Inside);
                }
                let dim = !e.is_dir && !e.matches;
                let color = if dim { p.muted } else { p.text };
                let icon_rect = Rect::from_center_size(rect.left_center() + Vec2::new(14.0, 0.0), Vec2::splat(14.0));
                let icon_color = if e.is_dir { p.accent } else { p.muted };
                ui::paint_icon(&painter, icon_rect, if e.is_dir { Icon::Folder } else { Icon::File }, icon_color);
                let font = FontId::proportional(13.0);
                let galley = elided(&painter, &e.name, font.clone(), color, name_w - 34.0);
                painter.galley(rect.left_center() + Vec2::new(28.0, -galley.size().y / 2.0), galley, color);
                if !e.is_dir {
                    painter.text(rect.min + Vec2::new(name_w + size_w, ROW_H / 2.0), Align2::RIGHT_CENTER, format_size(e.size), FontId::proportional(12.0), p.muted);
                }
                if date_w > 0.0
                    && let Some(m) = e.modified
                {
                    painter.text(rect.min + Vec2::new(name_w + size_w + 12.0, ROW_H / 2.0), Align2::LEFT_CENTER, format_time(m, SystemTime::now()), FontId::proportional(12.0), p.muted);
                }
                if resp.double_clicked() {
                    activated = Some(r);
                } else if resp.clicked() {
                    let m = ui.input(|i| i.modifiers);
                    clicked = Some((r, m.command, m.shift));
                }
            }
        });
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("fb_scroll"), shown.state.clamped_offset().y));
        if let Some((r, toggle, range)) = clicked {
            self.select(r, toggle, range);
        }
        if let Some(r) = activated {
            out = self.activate(r);
        }
        out
    }

    fn footer(&mut self, ui: &mut egui::Ui) -> Outcome {
        let mut out = Outcome::None;
        let p = ui::palette(ui);
        if let Some(path) = self.confirm_overwrite.clone() {
            ui.horizontal(|ui| {
                let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                ui.colored_label(p.danger, format!("“{name}” already exists. Replace it?"));
                if ui::button(ui, None, "Replace", true).clicked() {
                    out = Outcome::Save(path.clone());
                }
                if ui::button(ui, None, "Keep it", false).clicked() {
                    self.confirm_overwrite = None;
                }
            });
            ui.add_space(4.0);
        }
        ui.horizontal(|ui| {
            match &self.mode {
                Mode::Open => {
                    let before = self.show_all;
                    egui::ComboBox::from_id_salt("fb_types")
                        .width(150.0)
                        .selected_text(if self.show_all { "All files" } else { "Supported files" })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.show_all, false, "Supported files")
                                .on_hover_text(crate::io::EXTENSIONS.join(" "));
                            ui.selectable_value(&mut self.show_all, true, "All files");
                        });
                    if before != self.show_all {
                        self.apply_filter();
                    }
                }
                Mode::Save { ext, .. } => {
                    ui.label("Name");
                    let r = ui.add(egui::TextEdit::singleline(&mut self.name_text).id(egui::Id::unique("fb_name")).desired_width((ui.available_width() - 330.0).max(120.0)));
                    if self.first_frame {
                        r.request_focus();
                        // select the name without its extension
                        if let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), r.id) {
                            let stem = self.name_text.strip_suffix(ext).unwrap_or(&self.name_text).chars().count();
                            state.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(stem))));
                            state.store(ui.ctx(), r.id);
                        }
                    }
                    if r.changed() {
                        self.confirm_overwrite = None;
                    }
                    if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        self.key_used = true;
                        out = self.confirm_save();
                    }
                }
            }
            if ui.checkbox(&mut self.show_hidden, "Hidden").on_hover_text("Show hidden files (Ctrl+H)").changed() {
                self.apply_filter();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (label, enabled) = match self.mode {
                    Mode::Open => {
                        let n = self.selected_files().len();
                        let dir = self.cursor.is_some_and(|c| c < self.visible.len() && self.row(c).is_dir);
                        (if n > 1 { format!("Open {n} files") } else { "Open".into() }, n > 0 || dir)
                    }
                    Mode::Save { .. } => ("Save".into(), !self.name_text.trim().is_empty()),
                };
                if ui.add_enabled_ui(enabled, |ui| ui::button(ui, None, &label, true)).inner.clicked() {
                    out = self.confirm();
                }
                if ui::button(ui, None, "Cancel", false).clicked() {
                    out = Outcome::Cancel;
                }
                if let Mode::Open = self.mode {
                    let files: Vec<&Entry> = self.visible.iter().map(|&i| &self.entries[i]).filter(|e| !e.is_dir && self.selected.contains(&e.name)).collect();
                    if !files.is_empty() {
                        let total: u64 = files.iter().map(|e| e.size).sum();
                        ui.label(egui::RichText::new(format!("{} selected · {}", files.len(), format_size(total))).color(p.muted));
                    }
                }
            });
        });
        out
    }

    /// Keyboard, when no text field is being edited (the filter lets arrows and Enter through).
    fn keys(&mut self, ctx: &egui::Context) -> Outcome {
        let focused = ctx.memory(|m| m.focused());
        let in_filter = focused == Some(egui::Id::unique("fb_filter"));
        let in_text = ctx.egui_wants_keyboard_input() && !in_filter;
        let (down, up, enter, back, all, edit, hidden, home_k, end_k, shift, typed) = ctx.input(|i| {
            let typed: String = i
                .events
                .iter()
                .filter_map(|e| match e {
                    egui::Event::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect();
            (
                i.key_pressed(Key::ArrowDown),
                i.key_pressed(Key::ArrowUp),
                i.key_pressed(Key::Enter),
                i.key_pressed(Key::Backspace) || (i.modifiers.alt && i.key_pressed(Key::ArrowUp)),
                i.modifiers.command && i.key_pressed(Key::A),
                i.modifiers.command && i.key_pressed(Key::L),
                i.modifiers.command && i.key_pressed(Key::H),
                i.key_pressed(Key::Home),
                i.key_pressed(Key::End),
                i.modifiers.shift,
                typed,
            )
        });
        if edit {
            self.editing_path = true;
            return Outcome::None;
        }
        if hidden {
            self.show_hidden = !self.show_hidden;
            self.apply_filter();
        }
        if in_text || self.key_used {
            return Outcome::None;
        }
        let n = self.visible.len();
        if back && !in_filter {
            if let Some(parent) = self.dir.parent() {
                self.go(parent.to_path_buf());
            }
            return Outcome::None;
        }
        if all && !in_filter && matches!(self.mode, Mode::Open) {
            self.selected = self.visible.iter().map(|&i| &self.entries[i]).filter(|e| !e.is_dir).map(|e| e.name.clone()).collect();
            return Outcome::None;
        }
        let target = if n == 0 {
            None
        } else if down {
            Some(self.cursor.map_or(0, |c| (c + 1).min(n - 1)))
        } else if up {
            Some(self.cursor.map_or(0, |c| c.saturating_sub(1)))
        } else if home_k && !in_filter {
            Some(0)
        } else if end_k && !in_filter {
            Some(n - 1)
        } else {
            None
        };
        if let Some(t) = target {
            self.select(t, false, shift);
            self.scroll_to_cursor = true;
            return Outcome::None;
        }
        if enter {
            if let Some(c) = self.cursor.filter(|&c| c < n) {
                // a folder under the cursor is entered; files: open the selection
                if self.row(c).is_dir || self.selected.is_empty() {
                    return self.activate(c);
                }
            }
            return self.confirm();
        }
        // type to filter
        if !in_filter && !typed.is_empty() && !typed.chars().any(char::is_control) {
            self.filter.push_str(&typed);
            self.apply_filter();
            ctx.memory_mut(|m| m.request_focus(egui::Id::unique("fb_filter")));
        }
        Outcome::None
    }
}

/// Path components as (label, path) for the breadcrumb.
fn crumbs(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut v: Vec<(String, PathBuf)> = dir
        .ancestors()
        .map(|a| {
            let label = match a.file_name() {
                Some(n) => n.to_string_lossy().to_string(),
                None => a.display().to_string(),
            };
            (if label.is_empty() { "/".into() } else { label }, a.to_path_buf())
        })
        .collect();
    v.reverse();
    // the home folder as "~" rather than its ancestors
    if let Some(h) = home()
        && let Some(k) = v.iter().position(|(_, p)| *p == h)
    {
        v.drain(..k);
        v[0].0 = "Home".into();
    }
    v
}

fn dir_label(d: &Path) -> String {
    d.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| d.display().to_string())
}

/// The usual folders that exist on this system.
fn places() -> Vec<(String, PathBuf)> {
    let mut v = Vec::new();
    let mut add = |label: &str, p: PathBuf| {
        if p.is_dir() && !v.iter().any(|(_, q)| *q == p) {
            v.push((label.to_string(), p));
        }
    };
    if cfg!(target_os = "android") {
        add("Internal storage", PathBuf::from("/storage/emulated/0"));
        add("Downloads", PathBuf::from("/storage/emulated/0/Download"));
        add("Documents", PathBuf::from("/storage/emulated/0/Documents"));
    }
    if let Some(h) = home() {
        add("Home", h.clone());
        for (label, sub) in [("Desktop", "Desktop"), ("Documents", "Documents"), ("Downloads", "Downloads"), ("Bureau", "Bureau"), ("Téléchargements", "Téléchargements")] {
            add(label, h.join(sub));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        add(&dir_label(&cwd), cwd);
    }
    if cfg!(windows) {
        for d in b'C'..=b'Z' {
            let root = PathBuf::from(format!("{}:\\", d as char));
            if root.exists() {
                add(&format!("{}:", d as char), root);
            }
        }
    } else if cfg!(target_os = "macos") {
        if let Ok(rd) = std::fs::read_dir("/Volumes") {
            for e in rd.flatten() {
                add(&e.file_name().to_string_lossy(), e.path());
            }
        }
    } else {
        // mounted drives (udisks), then the root
        let user = std::env::var("USER").unwrap_or_default();
        for base in [format!("/run/media/{user}"), format!("/media/{user}"), "/mnt".into()] {
            if let Ok(rd) = std::fs::read_dir(&base) {
                for e in rd.flatten() {
                    add(&e.file_name().to_string_lossy(), e.path());
                }
            }
        }
        if !cfg!(target_os = "android") {
            add("Computer", PathBuf::from("/"));
        }
    }
    v
}

pub fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from)
}

fn expand_home(s: &str) -> PathBuf {
    match s.strip_prefix('~') {
        Some(rest) if rest.is_empty() || rest.starts_with('/') || rest.starts_with('\\') => match home() {
            Some(h) => h.join(rest.trim_start_matches(['/', '\\'])),
            None => PathBuf::from(s),
        },
        _ => PathBuf::from(s),
    }
}

/// Windows: canonicalize gives \\?\C:\..., shown and joined as C:\...
fn strip_verbatim(p: PathBuf) -> PathBuf {
    match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(s) if !s.starts_with("UNC") => PathBuf::from(s),
        _ => p,
    }
}

/// Names compared case-insensitively, with numbers by value (file2 < file10).
fn natural_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let (mut x, mut y) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (x.peek().copied(), y.peek().copied()) {
            (None, None) => return a.cmp(b),
            (None, _) => return std::cmp::Ordering::Less,
            (_, None) => return std::cmp::Ordering::Greater,
            (Some(c), Some(d)) if c.is_ascii_digit() && d.is_ascii_digit() => {
                let take = |it: &mut std::iter::Peekable<std::str::Chars>| {
                    let mut s = String::new();
                    while let Some(&c) = it.peek().filter(|c| c.is_ascii_digit()) {
                        s.push(c);
                        it.next();
                    }
                    s
                };
                let (m, n) = (take(&mut x), take(&mut y));
                let (mt, nt) = (m.trim_start_matches('0'), n.trim_start_matches('0'));
                let o = mt.len().cmp(&nt.len()).then_with(|| mt.cmp(nt));
                if o.is_ne() {
                    return o;
                }
            }
            (Some(c), Some(d)) => {
                let o = c.to_lowercase().cmp(d.to_lowercase());
                if o.is_ne() {
                    return o;
                }
                x.next();
                y.next();
            }
        }
    }
}

fn format_size(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1000.0 && u < UNITS.len() - 1 {
        v /= 1000.0;
        u += 1;
    }
    match u {
        0 => format!("{n} B"),
        _ if v < 10.0 => format!("{v:.1} {}", UNITS[u]),
        _ => format!("{v:.0} {}", UNITS[u]),
    }
}

/// Recent dates relative to now ("5 min ago"), older ones as YYYY-MM-DD (UTC).
fn format_time(t: SystemTime, now: SystemTime) -> String {
    if let Ok(d) = now.duration_since(t) {
        let s = d.as_secs();
        match s {
            0..60 => return "just now".into(),
            60..3600 => return format!("{} min ago", s / 60),
            3600..86_400 => return format!("{} h ago", s / 3600),
            86_400..604_800 => return format!("{} days ago", s / 86_400).replace("1 days", "yesterday").replace("yesterday ago", "yesterday"),
            _ => {}
        }
    }
    let secs = t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    format!("{y:04}-{m:02}-{d:02}")
}

/// Days since 1970-01-01 to (year, month, day) (H. Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// One line of text, cut with "…" to fit `width`.
fn elided(painter: &egui::Painter, text: &str, font: FontId, color: Color32, width: f32) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_string(), font, color);
    job.wrap = egui::text::TextWrapping { max_width: width.max(10.0), max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
    painter.layout_job(job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn sizes_and_dates() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(1_530), "1.5 KB");
        assert_eq!(format_size(48_000_000), "48 MB");
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_766_000_000);
        assert_eq!(format_time(now - Duration::from_secs(10), now), "just now");
        assert_eq!(format_time(now - Duration::from_secs(300), now), "5 min ago");
        assert_eq!(format_time(now - Duration::from_secs(90_000), now), "yesterday");
        assert_eq!(format_time(now - Duration::from_secs(3 * 86_400), now), "3 days ago");
        assert_eq!(format_time(SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000), now), "2023-11-14");
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
    }

    #[test]
    fn natural_order() {
        let mut v = vec!["sub-10", "Sub-2", "sub-1", "a.nii", "B.trk"];
        v.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(v, ["a.nii", "B.trk", "sub-1", "Sub-2", "sub-10"]);
    }

    fn browser(mode: Mode) -> (FileBrowser, PathBuf) {
        let dir = std::env::temp_dir().join(format!("tv_fb_{}_{}", std::process::id(), rand_suffix()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for f in ["b.tck", "a.nii.gz", "notes.txt", ".hidden.trk", "c.png"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        (FileBrowser::new(mode, dir.clone()), dir)
    }

    fn rand_suffix() -> u128 {
        SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos()
    }

    fn names(b: &FileBrowser) -> Vec<&str> {
        b.visible.iter().map(|&i| b.entries[i].name.as_str()).collect()
    }

    #[test]
    fn listing_selection_and_save() {
        let (mut b, dir) = browser(Mode::Open);
        assert_eq!(names(&b), ["sub", "a.nii.gz", "b.tck", "c.png"]);
        b.show_hidden = true;
        b.show_all = true;
        b.apply_filter();
        assert_eq!(names(&b), ["sub", ".hidden.trk", "a.nii.gz", "b.tck", "c.png", "notes.txt"]);
        b.show_hidden = false;
        b.show_all = false;
        b.apply_filter();
        // click, Shift+click: a range of files (folders are not selected)
        b.select(0, false, false);
        b.select(3, false, true);
        assert_eq!(b.selected_files(), [dir.join("a.nii.gz"), dir.join("b.tck"), dir.join("c.png")]);
        // Ctrl+click removes one
        b.select(2, true, false);
        assert_eq!(b.selected_files(), [dir.join("a.nii.gz"), dir.join("c.png")]);
        assert!(matches!(b.confirm(), Outcome::Open(f) if f.len() == 2));
        // filter
        b.filter = "TCK".into();
        b.apply_filter();
        assert_eq!(names(&b), ["b.tck"]);
        // into a folder and back: the cursor comes back on it
        b.filter.clear();
        b.apply_filter();
        assert!(matches!(b.activate(0), Outcome::None));
        assert!(b.dir.ends_with("sub"));
        let parent = b.dir.parent().unwrap().to_path_buf();
        b.go(parent);
        assert_eq!(b.cursor_name().as_deref(), Some("sub"));
        // a folder that cannot be read: stay
        let here = b.dir.clone();
        assert!(!b.go(dir.join("missing")));
        assert_eq!(b.dir, here);
        assert!(b.error.is_some());

        // save: extension added, overwrite asks first
        let (mut s, sdir) = browser(Mode::Save { default_name: "shot.png".into(), ext: ".png" });
        assert_eq!(names(&s), ["sub", "c.png"]);
        s.name_text = "out".into();
        assert!(matches!(s.confirm(), Outcome::Save(p) if p == sdir.join("out.png")));
        s.name_text = "c.png".into();
        assert!(matches!(s.confirm(), Outcome::None));
        assert!(s.confirm_overwrite.is_some());
        assert!(matches!(s.confirm(), Outcome::Save(p) if p == sdir.join("c.png")));
        s.name_text = "sub/x".into();
        assert!(matches!(s.confirm(), Outcome::Save(p) if p == sdir.join("sub").join("x.png")));
        s.name_text = "nowhere/x".into();
        assert!(matches!(s.confirm(), Outcome::None) && s.error.is_some());
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(sdir);
    }

    /// One frame of the dialog with these input events.
    fn frame(ctx: &egui::Context, b: &mut FileBrowser, events: Vec<egui::Event>) -> Outcome {
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, Vec2::new(1000.0, 700.0))),
            events,
            ..Default::default()
        };
        let mut out = Outcome::None;
        let _ = ctx.run_ui(raw, |ui| out = b.ui(ui.ctx()));
        out
    }

    fn key(k: Key) -> egui::Event {
        egui::Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Default::default() }
    }

    #[test]
    fn keyboard() {
        let ctx = egui::Context::default();
        // save over an existing file: Enter in the name field asks first, a second Enter replaces
        let (mut s, sdir) = browser(Mode::Save { default_name: "c.png".into(), ext: ".png" });
        assert!(matches!(frame(&ctx, &mut s, vec![]), Outcome::None));
        assert!(matches!(frame(&ctx, &mut s, vec![]), Outcome::None));
        assert!(matches!(frame(&ctx, &mut s, vec![key(Key::Enter)]), Outcome::None));
        assert!(s.confirm_overwrite.is_some());
        assert!(matches!(frame(&ctx, &mut s, vec![key(Key::Enter)]), Outcome::Save(p) if p == sdir.join("c.png")));

        // open: typing filters, arrows move, Escape in the filter clears it, Escape again cancels
        let ctx = egui::Context::default();
        let (mut b, dir) = browser(Mode::Open);
        frame(&ctx, &mut b, vec![]);
        frame(&ctx, &mut b, vec![egui::Event::Text("t".into())]);
        frame(&ctx, &mut b, vec![egui::Event::Text("ck".into())]);
        assert_eq!(b.filter, "tck");
        assert_eq!(names(&b), ["b.tck"]);
        assert!(matches!(frame(&ctx, &mut b, vec![key(Key::Escape)]), Outcome::None));
        assert_eq!(names(&b).len(), 4);
        assert_eq!(b.cursor_name().as_deref(), Some("b.tck"));
        frame(&ctx, &mut b, vec![key(Key::ArrowUp)]);
        assert_eq!(b.cursor_name().as_deref(), Some("a.nii.gz"));
        assert!(matches!(frame(&ctx, &mut b, vec![key(Key::Enter)]), Outcome::Open(f) if f == [dir.join("a.nii.gz")]));
        frame(&ctx, &mut b, vec![key(Key::Home)]);
        frame(&ctx, &mut b, vec![key(Key::Enter)]);
        assert!(b.dir.ends_with("sub"));
        frame(&ctx, &mut b, vec![key(Key::Backspace)]);
        assert_eq!(b.cursor_name().as_deref(), Some("sub"));
        assert!(matches!(frame(&ctx, &mut b, vec![key(Key::Escape)]), Outcome::Cancel));
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(sdir);
    }

    #[test]
    fn paths() {
        assert_eq!(crumbs(Path::new("/a/b")).last().unwrap().0, "b");
        if let Some(h) = home() {
            assert_eq!(expand_home("~/x"), h.join("x"));
            assert_eq!(crumbs(&h.join("data"))[0].0, "Home");
        }
        assert_eq!(expand_home("~user/x"), PathBuf::from("~user/x"));
    }
}
