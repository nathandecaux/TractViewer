//! 3D orbit camera and 2D slice view cameras. World frame is RAS+ (x right, y anterior, z superior).

use crate::math::{self, M4, V3};

#[derive(Clone, Debug)]
pub struct Cam3 {
    pub target: [f64; 3],
    pub dist: f64,
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub back: [f64; 3],
    pub fov: f64,
}

impl Default for Cam3 {
    fn default() -> Self {
        let mut c = Cam3 { target: [0.0; 3], dist: 300.0, right: [1.0, 0.0, 0.0], up: [0.0, 1.0, 0.0], back: [0.0, 0.0, 1.0], fov: 30.0 };
        c.preset('L');
        c
    }
}

impl Cam3 {
    pub fn eye(&self) -> [f64; 3] {
        [self.target[0] + self.back[0] * self.dist, self.target[1] + self.back[1] * self.dist, self.target[2] + self.back[2] * self.dist]
    }
    pub fn view(&self) -> M4 {
        math::view_from_basis(self.right, self.up, self.back, self.eye())
    }
    pub fn proj(&self, aspect: f64) -> M4 {
        math::perspective(self.fov, aspect.max(1e-3), self.dist * 0.01, self.dist * 20.0)
    }
    /// View from one side: L R A P S I.
    pub fn preset(&mut self, side: char) {
        let (back, up) = match side {
            'L' => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            'R' => ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            'A' => ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            'P' => ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            'S' => ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            _ => ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        };
        self.back = back;
        self.up = up;
        self.right = math::cross3(up, back);
    }
    /// Turntable rotation: horizontal drag around world z, vertical around the camera right axis.
    pub fn orbit(&mut self, dx: f64, dy: f64) {
        let z = [0.0, 0.0, 1.0];
        let a = -dx * 0.008;
        self.right = math::rotate(self.right, z, a);
        self.up = math::rotate(self.up, z, a);
        self.back = math::rotate(self.back, z, a);
        let b = -dy * 0.008;
        let r = self.right;
        self.up = math::rotate(self.up, r, b);
        self.back = math::rotate(self.back, r, b);
        self.orthonormalize();
    }
    /// Rotate around the world vertical axis (GIF recording).
    pub fn spin(&mut self, angle: f64) {
        let z = [0.0, 0.0, 1.0];
        self.right = math::rotate(self.right, z, angle);
        self.up = math::rotate(self.up, z, angle);
        self.back = math::rotate(self.back, z, angle);
    }
    /// Turn the camera up (positive) or down around its right axis (record elevation).
    pub fn tilt(&mut self, angle: f64) {
        let r = self.right;
        self.up = math::rotate(self.up, r, -angle);
        self.back = math::rotate(self.back, r, -angle);
        self.orthonormalize();
    }
    /// Show the objects as if rotated by (x, y, z) degrees (x first) about the target: the camera
    /// turns by the inverse rotation.
    pub fn rotate_objects(&mut self, [rx, ry, rz]: [f64; 3]) {
        for (axis, a) in [([0.0, 0.0, 1.0], rz), ([0.0, 1.0, 0.0], ry), ([1.0, 0.0, 0.0], rx)] {
            let a = -a.to_radians();
            self.right = math::rotate(self.right, axis, a);
            self.up = math::rotate(self.up, axis, a);
            self.back = math::rotate(self.back, axis, a);
        }
        self.orthonormalize();
    }
    fn orthonormalize(&mut self) {
        self.back = math::norm3(self.back);
        self.right = math::norm3(math::cross3(self.up, self.back));
        self.up = math::cross3(self.back, self.right);
    }
    pub fn pan(&mut self, dx: f64, dy: f64, height_px: f64) {
        let s = 2.0 * self.dist * (self.fov.to_radians() / 2.0).tan() / height_px.max(1.0);
        for k in 0..3 {
            self.target[k] += (-self.right[k] * dx + self.up[k] * dy) * s;
        }
    }
    pub fn zoom(&mut self, factor: f64) {
        self.dist = (self.dist * factor).clamp(1e-2, 1e6);
    }
    pub fn fit(&mut self, lo: V3, hi: V3) {
        for k in 0..3 {
            self.target[k] = ((lo[k] + hi[k]) / 2.0) as f64;
        }
        let r = (0..3).map(|k| ((hi[k] - lo[k]) as f64 / 2.0).powi(2)).sum::<f64>().sqrt().max(1.0);
        self.dist = r / (self.fov.to_radians() / 2.0).sin() * 1.05;
    }
}

/// Orthographic slice view along `axis` (0 sagittal, 1 coronal, 2 axial), radiological convention.
#[derive(Clone, Debug)]
pub struct View2 {
    pub axis: usize,
    pub center: V3,
    pub mm_per_px: f32,
}

impl View2 {
    pub fn new(axis: usize) -> Self {
        View2 { axis, center: [0.0; 3], mm_per_px: 1.0 }
    }
    pub fn name(&self) -> &'static str {
        ["Sagittal", "Coronal", "Axial"][self.axis]
    }
    /// Screen right and up directions (world).
    pub fn basis(&self) -> (V3, V3) {
        match self.axis {
            0 => ([0.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            1 => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            _ => ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        }
    }
    pub fn view(&self, cursor: V3) -> M4 {
        let (r, u) = self.basis();
        let b = math::cross(r, u);
        let mut eye = self.center;
        eye[self.axis] = cursor[self.axis];
        let f = |v: V3| [v[0] as f64, v[1] as f64, v[2] as f64];
        math::view_from_basis(f(r), f(u), f(b), f(eye))
    }
    pub fn proj(&self, w: f32, h: f32) -> M4 {
        let (hw, hh) = ((w * self.mm_per_px / 2.0) as f64, (h * self.mm_per_px / 2.0) as f64);
        math::ortho(-hw, hw, -hh, hh, -1e5, 1e5)
    }
    /// Screen offset (pixels from the view centre, y down) -> world point on the slice.
    pub fn to_world(&self, off: [f32; 2], cursor: V3) -> V3 {
        let (r, u) = self.basis();
        let mut p = self.center;
        p[self.axis] = cursor[self.axis];
        math::add(p, math::add(math::scale(r, off[0] * self.mm_per_px), math::scale(u, -off[1] * self.mm_per_px)))
    }
    /// World point -> screen offset from the view centre (pixels, y down).
    pub fn to_screen(&self, p: V3) -> [f32; 2] {
        let (r, u) = self.basis();
        let d = math::sub(p, self.center);
        [math::dot(d, r) / self.mm_per_px, -math::dot(d, u) / self.mm_per_px]
    }
    pub fn fit(&mut self, lo: V3, hi: V3, w: f32, h: f32) {
        self.center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
        let (r, u) = self.basis();
        let ext = math::sub(hi, lo);
        let ew = (0..3).map(|k| (ext[k] * r[k]).abs()).sum::<f32>().max(1.0);
        let eh = (0..3).map(|k| (ext[k] * u[k]).abs()).sum::<f32>().max(1.0);
        self.mm_per_px = (ew / w.max(10.0)).max(eh / h.max(10.0)) * 1.08;
    }
}

/// Anatomical letter of a world direction.
pub fn letter(d: V3) -> &'static str {
    let k = (0..3).max_by(|&a, &b| d[a].abs().partial_cmp(&d[b].abs()).unwrap()).unwrap();
    match (k, d[k] > 0.0) {
        (0, true) => "R",
        (0, false) => "L",
        (1, true) => "A",
        (1, false) => "P",
        (2, true) => "S",
        _ => "I",
    }
}
