//! Look and feel: light/dark palettes following the system, the system UI font, and the
//! small custom widgets of the interface (segmented buttons, icon buttons, tabs, histogram).

use crate::colormap;
use eframe::egui::{self, Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, TextStyle, Vec2};

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: Color32,
    pub panel: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub border: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub input: Color32,
    pub danger: Color32,
}

const fn hex(h: u32) -> Color32 {
    Color32::from_rgb((h >> 16) as u8, (h >> 8) as u8, h as u8)
}

pub const LIGHT: Palette = Palette {
    bg: hex(0xf6f7f9),
    panel: hex(0xffffff),
    text: hex(0x1d2330),
    muted: hex(0x6b7385),
    border: hex(0xe1e4ea),
    accent: hex(0x2f6fed),
    accent_soft: hex(0xe8efff),
    input: hex(0xffffff),
    danger: hex(0xc93a3a),
};

pub const DARK: Palette = Palette {
    bg: hex(0x12151b),
    panel: hex(0x1a1e26),
    text: hex(0xe6e9ef),
    muted: hex(0x8b93a5),
    border: hex(0x2b313d),
    accent: hex(0x6e9bff),
    accent_soft: hex(0x24304a),
    input: hex(0x12151b),
    danger: hex(0xff7b7b),
};

/// Colors of the x (sagittal), y (coronal) and z (axial) axes.
pub const AXIS_COLORS: [Color32; 3] = [hex(0xe05252), hex(0x3fae5a), hex(0x4a7be0)];

pub fn palette(ui: &egui::Ui) -> Palette {
    if ui.visuals().dark_mode { DARK } else { LIGHT }
}

fn visuals(p: &Palette, dark: bool) -> egui::Visuals {
    let mut v = if dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    v.panel_fill = p.panel;
    v.window_fill = p.panel;
    v.window_stroke = Stroke::new(1.0, p.border);
    v.faint_bg_color = p.bg;
    v.extreme_bg_color = p.input;
    v.text_edit_bg_color = Some(p.input);
    v.override_text_color = Some(p.text);
    v.hyperlink_color = p.accent;
    v.error_fg_color = p.danger;
    v.selection.bg_fill = p.accent;
    v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
    v.slider_trailing_fill = true;
    v.handle_shape = egui::style::HandleShape::Circle;
    v.window_corner_radius = CornerRadius::same(10);
    v.menu_corner_radius = CornerRadius::same(8);
    let r = CornerRadius::same(6);
    let w = &mut v.widgets;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    w.noninteractive.corner_radius = r;
    for (wv, border) in [(&mut w.inactive, p.border), (&mut w.hovered, p.accent), (&mut w.active, p.accent), (&mut w.open, p.accent)] {
        wv.bg_fill = p.input;
        wv.weak_bg_fill = p.input;
        wv.bg_stroke = Stroke::new(1.0, border);
        wv.fg_stroke = Stroke::new(1.0, p.text);
        wv.corner_radius = r;
        wv.expansion = 0.0;
    }
    w.active.weak_bg_fill = p.accent_soft;
    w.active.bg_fill = p.accent_soft;
    // slider rail / checkbox fill
    w.inactive.bg_fill = if dark { hex(0x2b313d) } else { hex(0xdde1e8) };
    v
}

/// Theme following the system, the system UI font, sizes close to the original (13 px text).
pub fn setup(ctx: &egui::Context) {
    ctx.set_visuals_of(egui::Theme::Light, visuals(&LIGHT, false));
    ctx.set_visuals_of(egui::Theme::Dark, visuals(&DARK, true));
    ctx.set_theme(match std::env::var("TRACTVIEWER_THEME").as_deref() {
        Ok("light") => egui::ThemePreference::Light,
        Ok("dark") => egui::ThemePreference::Dark,
        _ => egui::ThemePreference::System,
    });
    for theme in [egui::Theme::Light, egui::Theme::Dark] {
        ctx.style_mut_of(theme, |s| {
            s.text_styles = [
                (TextStyle::Small, FontId::new(11.0, FontFamily::Proportional)),
                (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
                (TextStyle::Button, FontId::new(12.5, FontFamily::Proportional)),
                (TextStyle::Heading, FontId::new(14.0, FontFamily::Proportional)),
                (TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace)),
            ]
            .into();
            s.spacing.item_spacing = Vec2::new(6.0, 6.0);
            s.spacing.button_padding = Vec2::new(8.0, 3.0);
            s.spacing.interact_size.y = 24.0;
            s.spacing.slider_width = 180.0;
            s.spacing.combo_width = 200.0;
        });
    }
    if let Some(bytes) = system_font() {
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert("system-ui".into(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
        if let Some(f) = fonts.families.get_mut(&FontFamily::Proportional) {
            f.insert(0, "system-ui".into());
        }
        ctx.set_fonts(fonts);
    }
}

/// The operating system's UI font, when it can be found.
fn system_font() -> Option<Vec<u8>> {
    #[allow(unused_mut)]
    let mut cands: Vec<std::path::PathBuf> = Vec::new();
    #[cfg(target_os = "linux")]
    {
        if let Ok(out) = std::process::Command::new("fc-match").args(["-f", "%{file}", "system-ui"]).output() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !p.is_empty() {
                cands.push(p.into());
            }
        }
        for p in [
            "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/TTF/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            cands.push(p.into());
        }
    }
    #[cfg(target_os = "windows")]
    cands.push(r"C:\Windows\Fonts\segoeui.ttf".into());
    #[cfg(target_os = "android")]
    {
        cands.push("/system/fonts/Roboto-Regular.ttf".into());
        cands.push("/system/fonts/RobotoStatic-Regular.ttf".into());
    }
    #[cfg(target_os = "macos")]
    {
        cands.push("/System/Library/Fonts/SFNS.ttf".into());
        cands.push("/System/Library/Fonts/Supplemental/Arial.ttf".into());
    }
    cands
        .into_iter()
        .filter(|p| {
            let e = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            e == "ttf" || e == "otf"
        })
        .find_map(|p| std::fs::read(p).ok())
}

/// Small uppercase muted heading ("LAYERS", "SLICES").
pub fn section(ui: &mut egui::Ui, text: &str) {
    let p = palette(ui);
    ui.label(egui::RichText::new(text.to_uppercase()).size(11.0).color(p.muted).strong().extra_letter_spacing(0.7));
}

/// Muted field label above a control.
pub fn field(ui: &mut egui::Ui, text: &str) {
    let p = palette(ui);
    ui.label(egui::RichText::new(text).size(12.0).color(p.muted));
}

#[derive(Clone, Copy)]
pub enum Icon {
    Folder,
    Camera,
    Refresh,
    Panel,
    Sliders,
    Gear,
    Close,
    Collapse,
    File,
    Up,
}

/// Draw an icon in a square rect.
pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let s = Stroke::new(1.4, color);
    let c = rect.center();
    let r = rect.width().min(rect.height()) / 2.0;
    let p = |x: f32, y: f32| Pos2::new(c.x + x * r, c.y + y * r);
    match icon {
        Icon::Folder => {
            painter.add(Shape::closed_line(vec![p(-0.9, -0.6), p(-0.25, -0.6), p(0.0, -0.35), p(0.9, -0.35), p(0.9, 0.7), p(-0.9, 0.7)], s));
        }
        Icon::Camera => {
            painter.rect_stroke(Rect::from_min_max(p(-0.9, -0.45), p(0.9, 0.7)), 2.0, s, egui::StrokeKind::Middle);
            painter.add(Shape::line(vec![p(-0.35, -0.45), p(-0.2, -0.75), p(0.2, -0.75), p(0.35, -0.45)], s));
            painter.circle_stroke(p(0.0, 0.12), r * 0.33, s);
        }
        Icon::Refresh => {
            let pts: Vec<Pos2> = (0..=20)
                .map(|i| {
                    let a = 0.6 + i as f32 / 20.0 * 5.0;
                    p(0.72 * a.cos(), 0.72 * a.sin())
                })
                .collect();
            let end = *pts.last().unwrap();
            painter.add(Shape::line(pts, s));
            let a = 5.6f32;
            let tip = end;
            let d = Vec2::new(-a.sin(), a.cos()) * r * 0.45;
            let n = Vec2::new(a.cos(), a.sin()) * r * 0.35;
            painter.add(Shape::line(vec![tip - d + n, tip, tip - d - n], s));
        }
        Icon::Panel => {
            painter.rect_stroke(Rect::from_min_max(p(-0.9, -0.75), p(0.9, 0.75)), 2.0, s, egui::StrokeKind::Middle);
            painter.line_segment([p(-0.25, -0.75), p(-0.25, 0.75)], s);
        }
        Icon::Sliders => {
            for (y, x) in [(-0.5, 0.35), (0.0, -0.35), (0.5, 0.2)] {
                painter.line_segment([p(-0.9, y), p(0.9, y)], s);
                painter.circle_filled(p(x, y), r * 0.2, color);
            }
        }
        Icon::Gear => {
            painter.circle_stroke(c, r * 0.4, s);
            for k in 0..8 {
                let a = k as f32 * std::f32::consts::PI / 4.0;
                painter.line_segment([p(0.55 * a.cos(), 0.55 * a.sin()), p(0.9 * a.cos(), 0.9 * a.sin())], s);
            }
        }
        Icon::Close => {
            painter.line_segment([p(-0.6, -0.6), p(0.6, 0.6)], s);
            painter.line_segment([p(-0.6, 0.6), p(0.6, -0.6)], s);
        }
        Icon::File => {
            // page with a folded corner
            painter.add(Shape::closed_line(vec![p(-0.6, -0.85), p(0.25, -0.85), p(0.65, -0.45), p(0.65, 0.85), p(-0.6, 0.85)], s));
            painter.add(Shape::line(vec![p(0.25, -0.85), p(0.25, -0.45), p(0.65, -0.45)], s));
        }
        Icon::Up => {
            painter.line_segment([p(0.0, 0.75), p(0.0, -0.7)], s);
            painter.add(Shape::line(vec![p(-0.55, -0.15), p(0.0, -0.7), p(0.55, -0.15)], s));
        }
        Icon::Collapse => {
            for dx in [-0.45, 0.25] {
                painter.add(Shape::line(vec![p(dx, -0.6), p(dx + 0.5, 0.0), p(dx, 0.6)], s));
            }
        }
    }
}

/// Bordered button with an optional icon; `active` uses the accent style.
pub fn button(ui: &mut egui::Ui, icon: Option<Icon>, text: &str, active: bool) -> Response {
    let p = palette(ui);
    let font = FontId::proportional(12.5);
    let galley = ui.painter().layout_no_wrap(text.to_string(), font, p.text);
    let icon_w = if icon.is_some() { 14.0 + if text.is_empty() { 0.0 } else { 6.0 } } else { 0.0 };
    let size = Vec2::new(galley.size().x + icon_w + 18.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let (fill, border) = if active { (p.accent_soft, p.accent) } else { (p.input, if hovered { p.accent } else { p.border }) };
    ui.painter().rect(rect, 6.0, fill, Stroke::new(1.0, border), egui::StrokeKind::Inside);
    let mut x = rect.left() + 9.0;
    if let Some(i) = icon {
        let ir = Rect::from_center_size(Pos2::new(x + 7.0, rect.center().y), Vec2::splat(14.0));
        paint_icon(ui.painter(), ir, i, if hovered && !active { p.accent } else { p.text });
        x += icon_w;
    }
    ui.painter().galley(Pos2::new(x, rect.center().y - galley.size().y / 2.0), galley, if hovered && !active { p.accent } else { p.text });
    resp
}

/// Borderless small icon button (row actions).
pub fn icon_button(ui: &mut egui::Ui, icon: Icon, tip: &str) -> Response {
    let p = palette(ui);
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(18.0), Sense::click());
    if resp.hovered() {
        ui.painter().rect_filled(rect, 4.0, p.bg);
    }
    paint_icon(ui.painter(), rect.shrink(4.0), icon, if resp.hovered() { p.text } else { p.muted });
    resp.on_hover_text(tip)
}

/// Attached buttons; returns the clicked index.
pub fn segmented(ui: &mut egui::Ui, items: &[&str], active: Option<usize>, min_w: f32, tips: &[&str]) -> Option<usize> {
    let p = palette(ui);
    let font = FontId::proportional(12.5);
    let mut clicked = None;
    let widths: Vec<f32> = items.iter().map(|t| ui.painter().layout_no_wrap(t.to_string(), font.clone(), p.text).size().x.max(min_w - 16.0) + 16.0).collect();
    let total = widths.iter().sum::<f32>();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(total, 26.0), Sense::hover());
    ui.painter().rect(rect, 6.0, p.input, Stroke::new(1.0, p.border), egui::StrokeKind::Inside);
    let mut x = rect.left();
    for (i, t) in items.iter().enumerate() {
        let r = Rect::from_min_size(Pos2::new(x, rect.top()), Vec2::new(widths[i], rect.height()));
        let resp = ui.interact(r, ui.scope_id().with(("seg", t, i)), Sense::click());
        let resp = if let Some(tip) = tips.get(i) { resp.on_hover_text(*tip) } else { resp };
        let is_active = active == Some(i);
        let cr = CornerRadius {
            nw: if i == 0 { 6 } else { 0 },
            sw: if i == 0 { 6 } else { 0 },
            ne: if i + 1 == items.len() { 6 } else { 0 },
            se: if i + 1 == items.len() { 6 } else { 0 },
        };
        if is_active {
            ui.painter().rect(r, cr, p.accent_soft, Stroke::new(1.0, p.accent), egui::StrokeKind::Inside);
        } else if i > 0 {
            ui.painter().line_segment([Pos2::new(r.left(), r.top() + 1.0), Pos2::new(r.left(), r.bottom() - 1.0)], Stroke::new(1.0, p.border));
        }
        let col = if resp.hovered() && !is_active { p.accent } else { p.text };
        ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, *t, font.clone(), col);
        if resp.clicked() {
            clicked = Some(i);
        }
        x += widths[i];
    }
    clicked
}

/// Underlined tabs.
pub fn tabs(ui: &mut egui::Ui, items: &[&str], current: &mut usize) {
    let p = palette(ui);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (i, t) in items.iter().enumerate() {
            let font = FontId::proportional(13.0);
            let g = ui.painter().layout_no_wrap(t.to_string(), font.clone(), p.text);
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(g.size().x + 20.0, 28.0), Sense::click());
            let active = *current == i;
            let col = if active || resp.hovered() { p.text } else { p.muted };
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, *t, if active { FontId::proportional(13.0) } else { font }, col);
            if active {
                ui.painter().line_segment([Pos2::new(rect.left(), rect.bottom() - 1.0), Pos2::new(rect.right(), rect.bottom() - 1.0)], Stroke::new(2.0, p.accent));
            }
            if resp.clicked() {
                *current = i;
            }
        }
    });
    let r = ui.min_rect();
    ui.painter().line_segment([Pos2::new(r.left(), ui.cursor().top() - 2.0), Pos2::new(r.right(), ui.cursor().top() - 2.0)], Stroke::new(1.0, p.border));
}

/// Horizontal gradient of a colormap.
pub fn paint_cmap(painter: &egui::Painter, rect: Rect, cmap: &str, reverse: bool) {
    let n = 48;
    let mut mesh = egui::Mesh::default();
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let c = if cmap == "labels" {
            colormap::label_color(1 + (t * 9.99) as i64)
        } else {
            colormap::sample(cmap, if reverse { 1.0 - t } else { t })
        };
        let col = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
        let x = rect.left() + rect.width() * t;
        mesh.colored_vertex(Pos2::new(x, rect.top()), col);
        mesh.colored_vertex(Pos2::new(x, rect.bottom()), col);
        if i > 0 {
            let k = (2 * i) as u32;
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k - 1, k + 1, k);
        }
    }
    painter.add(Shape::mesh(mesh));
}

/// Colormap picker: a combo box with the gradient of each map.
pub fn cmap_combo(ui: &mut egui::Ui, id: &str, cmap: &mut String, allow_labels: bool) -> bool {
    let before = cmap.clone();
    let width = ui.available_width();
    let resp = egui::ComboBox::from_id_salt(id).width(width - 8.0).selected_text(cmap.clone()).show_ui(ui, |ui| {
        for name in colormap::NAMES {
            if *name == "labels" && !allow_labels {
                continue;
            }
            let r = ui.selectable_value(cmap, name.to_string(), format!("{name:<12}"));
            let g = Rect::from_min_max(Pos2::new(r.rect.right() - 90.0, r.rect.top() + 5.0), Pos2::new(r.rect.right() - 6.0, r.rect.bottom() - 5.0));
            paint_cmap(ui.painter(), g, name, false);
        }
    });
    let r = resp.response.rect;
    let g = Rect::from_min_max(Pos2::new(r.left() + r.width() * 0.4, r.top() + 7.0), Pos2::new(r.right() - 24.0, r.bottom() - 7.0));
    paint_cmap(ui.painter(), g, cmap, false);
    *cmap != before
}

/// Histogram with the color range as a draggable ramp (min and max handles) and the colormap below.
/// Returns true when the range changed.
pub fn histogram(ui: &mut egui::Ui, h: &[u32], (lo, hi): (f32, f32), clim: &mut (f32, f32), cmap: &str, rev: bool) -> bool {
    let p = palette(ui);
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 120.0), Sense::click_and_drag());
    let painter = ui.painter_at(rect.expand(4.0));
    let plot = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - 10.0));
    let bar = Rect::from_min_max(Pos2::new(rect.left(), rect.bottom() - 7.0), rect.max);
    painter.rect_stroke(plot, 0.0, Stroke::new(1.0, p.border), egui::StrokeKind::Inside);
    let maxc = h.iter().map(|&c| (c as f32 + 1.0).ln()).fold(0.0f32, f32::max).max(1e-6);
    let span = (hi - lo).max(1e-30);
    let bars = if p.panel == DARK.panel { Color32::from_gray(90) } else { Color32::from_gray(185) };
    for (i, &c) in h.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let x0 = plot.left() + plot.width() * i as f32 / h.len() as f32;
        let x1 = plot.left() + plot.width() * (i + 1) as f32 / h.len() as f32;
        let hg = (plot.height() - 4.0) * (c as f32 + 1.0).ln() / maxc;
        painter.rect_filled(Rect::from_min_max(Pos2::new(x0 + 0.5, plot.bottom() - hg), Pos2::new(x1 - 0.5, plot.bottom())), 0.0, bars);
    }
    let to_x = |v: f32| plot.left() + plot.width() * ((v - lo) / span).clamp(0.0, 1.0);
    let to_v = |x: f32| lo + span * ((x - plot.left()) / plot.width()).clamp(0.0, 1.0);
    let (xa, xb) = (to_x(clim.0), to_x(clim.1));
    // ramp: 0 at min, full at max
    let pts = vec![Pos2::new(plot.left(), plot.bottom()), Pos2::new(xa, plot.bottom()), Pos2::new(xb, plot.top() + 6.0), Pos2::new(plot.right(), plot.top() + 6.0)];
    painter.add(Shape::line(pts, Stroke::new(1.5, p.accent)));
    painter.line_segment([Pos2::new(xa, plot.top()), Pos2::new(xa, plot.bottom())], Stroke::new(1.0, p.accent));
    painter.circle_filled(Pos2::new(xa, plot.bottom()), 4.0, p.accent);
    painter.circle_filled(Pos2::new(xb, plot.top() + 6.0), 4.0, p.accent);
    // colormap under the ramp: colors spread between min and max
    let mut mesh = egui::Mesh::default();
    let n = 64;
    for i in 0..=n {
        let x = bar.left() + bar.width() * i as f32 / n as f32;
        let t = ((to_v(x) - clim.0) / (clim.1 - clim.0).max(1e-30)).clamp(0.0, 1.0);
        let c = colormap::sample(cmap, if rev { 1.0 - t } else { t });
        let col = Color32::from_rgb((c[0] * 255.0) as u8, (c[1] * 255.0) as u8, (c[2] * 255.0) as u8);
        mesh.colored_vertex(Pos2::new(x, bar.top()), col);
        mesh.colored_vertex(Pos2::new(x, bar.bottom()), col);
        if i > 0 {
            let k = (2 * i) as u32;
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k - 1, k + 1, k);
        }
    }
    painter.add(Shape::mesh(mesh));
    // drag the nearest handle
    let id = resp.id.with("handle");
    let mut changed = false;
    if resp.drag_started() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let which = if (pos.x - xa).abs() <= (pos.x - xb).abs() { 0 } else { 1 };
            ui.data_mut(|d| d.insert_temp(id, which));
        }
    }
    if resp.dragged() || resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let which = if resp.clicked() {
                if (pos.x - xa).abs() <= (pos.x - xb).abs() { 0 } else { 1 }
            } else {
                ui.data(|d| d.get_temp::<i32>(id)).unwrap_or(0)
            };
            let v = to_v(pos.x);
            if which == 0 {
                clim.0 = v.min(clim.1);
            } else {
                clim.1 = v.max(clim.0);
            }
            changed = true;
        }
    }
    resp.on_hover_text("Drag the handles to set the color range");
    changed
}

/// Text on a dark rounded pill (readable over slices and any background).
pub fn pill(painter: &egui::Painter, pos: Pos2, align: egui::Align2, text: &str, color: Color32, size: f32) {
    let galley = painter.layout_no_wrap(text.to_string(), FontId::proportional(size), color);
    let sz = galley.size() + Vec2::new(10.0, 4.0);
    let r = align.anchor_size(pos, sz);
    painter.rect_filled(r, 4.0, Color32::from_rgba_unmultiplied(18, 21, 27, 166));
    painter.galley(r.min + Vec2::new(5.0, 2.0), galley, color);
}

/// Dashed outline of a rectangle.
pub fn dashed_rect(painter: &egui::Painter, r: Rect, stroke: Stroke) {
    let pts = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
    painter.extend(Shape::dashed_line(&pts, stroke, 8.0, 5.0));
}
