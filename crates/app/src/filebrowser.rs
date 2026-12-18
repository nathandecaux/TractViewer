//! Small built-in file dialog (open several files / save one), with no system dependency.

use eframe::egui;
use std::path::PathBuf;

pub enum Mode {
    Open,
    Save { default_name: String, ext: &'static str },
}

pub struct FileBrowser {
    pub mode: Mode,
    pub dir: PathBuf,
    path_text: String,
    name_text: String,
    entries: Vec<(String, bool)>,
    selected: Vec<String>,
    pub show_all: bool,
    error: Option<String>,
}

pub enum Outcome {
    None,
    Cancel,
    Open(Vec<PathBuf>),
    Save(PathBuf),
}

impl FileBrowser {
    pub fn new(mode: Mode, dir: PathBuf) -> Self {
        let name_text = match &mode {
            Mode::Save { default_name, .. } => default_name.clone(),
            _ => String::new(),
        };
        let mut b = FileBrowser {
            mode,
            path_text: dir.display().to_string(),
            dir,
            name_text,
            entries: Vec::new(),
            selected: Vec::new(),
            show_all: false,
            error: None,
        };
        b.refresh();
        b
    }

    fn refresh(&mut self) {
        self.entries.clear();
        self.selected.clear();
        self.path_text = self.dir.display().to_string();
        match std::fs::read_dir(&self.dir) {
            Ok(rd) => {
                for e in rd.flatten() {
                    let name = e.file_name().to_string_lossy().to_string();
                    if name.starts_with('.') {
                        continue;
                    }
                    let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false)
                        || (e.file_type().map(|t| t.is_symlink()).unwrap_or(false) && e.path().is_dir());
                    let keep = is_dir
                        || self.show_all
                        || match &self.mode {
                            Mode::Open => crate::io::is_supported(&name),
                            Mode::Save { ext, .. } => name.to_ascii_lowercase().ends_with(ext),
                        };
                    if keep {
                        self.entries.push((name, is_dir));
                    }
                }
                self.entries.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.to_lowercase().cmp(&b.0.to_lowercase())));
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub fn ui(&mut self, ctx: &egui::Context) -> Outcome {
        let mut out = Outcome::None;
        let title = match self.mode {
            Mode::Open => "Open files",
            Mode::Save { .. } => "Save as",
        };
        let mut open = true;
        egui::Window::new(title).open(&mut open).collapsible(false).default_size([560.0, 440.0]).show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Up").on_hover_text("Parent folder").clicked() {
                    if let Some(p) = self.dir.parent() {
                        self.dir = p.to_path_buf();
                        self.refresh();
                    }
                }
                if ui.button("Home").on_hover_text("Home").clicked() {
                    if let Some(h) = home() {
                        self.dir = h;
                        self.refresh();
                    }
                }
                let r = ui.add(egui::TextEdit::singleline(&mut self.path_text).desired_width(f32::INFINITY));
                if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    let p = PathBuf::from(self.path_text.trim());
                    if p.is_dir() {
                        self.dir = p;
                        self.refresh();
                    } else if p.is_file() {
                        if let Mode::Open = self.mode {
                            out = Outcome::Open(vec![p]);
                        }
                    }
                }
            });
            if let Some(e) = &self.error {
                ui.colored_label(egui::Color32::LIGHT_RED, e);
            }
            let footer = 64.0;
            egui::ScrollArea::vertical().max_height(ui.available_height() - footer).auto_shrink([false, false]).show(ui, |ui| {
                let mut enter: Option<String> = None;
                let mut pick: Option<String> = None;
                for (name, is_dir) in &self.entries {
                    let sel = self.selected.contains(name);
                    let label = if *is_dir { format!("[{name}]") } else { name.clone() };
                    let r = ui.selectable_label(sel, label);
                    if r.double_clicked() {
                        if *is_dir {
                            enter = Some(name.clone());
                        } else {
                            pick = Some(name.clone());
                        }
                    } else if r.clicked() && !*is_dir {
                        let multi = ui.input(|i| i.modifiers.command || i.modifiers.shift);
                        if matches!(self.mode, Mode::Save { .. }) {
                            self.name_text = name.clone();
                        } else if multi {
                            if sel {
                                self.selected.retain(|s| s != name);
                            } else {
                                self.selected.push(name.clone());
                            }
                        } else {
                            self.selected = vec![name.clone()];
                        }
                    } else if r.clicked() && *is_dir {
                        enter = Some(name.clone());
                    }
                }
                if let Some(d) = enter {
                    self.dir = self.dir.join(d);
                    self.refresh();
                }
                if let Some(f) = pick {
                    match self.mode {
                        Mode::Open => out = Outcome::Open(vec![self.dir.join(f)]),
                        Mode::Save { .. } => out = Outcome::Save(self.dir.join(f)),
                    }
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                if ui.checkbox(&mut self.show_all, "Show all files").changed() {
                    self.refresh();
                }
                if let Mode::Save { .. } = self.mode {
                    ui.label("Name:");
                    ui.text_edit_singleline(&mut self.name_text);
                }
            });
            ui.horizontal(|ui| {
                let label = match self.mode {
                    Mode::Open => format!("Open ({})", self.selected.len()),
                    Mode::Save { .. } => "Save".to_string(),
                };
                if ui.button(label).clicked() {
                    match &self.mode {
                        Mode::Open => {
                            if !self.selected.is_empty() {
                                out = Outcome::Open(self.selected.iter().map(|s| self.dir.join(s)).collect());
                            }
                        }
                        Mode::Save { ext, .. } => {
                            let mut n = self.name_text.trim().to_string();
                            if !n.is_empty() {
                                if !n.to_ascii_lowercase().ends_with(ext) {
                                    n += ext;
                                }
                                out = Outcome::Save(self.dir.join(n));
                            }
                        }
                    }
                }
                if ui.button("Cancel").clicked() {
                    out = Outcome::Cancel;
                }
            });
        });
        if !open {
            out = Outcome::Cancel;
        }
        out
    }
}

pub fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from)
}
