//! OpenGL renderer (GL 3.3 core). GPU objects live here; the UI queues uploads as jobs that
//! are executed inside the paint callbacks, where the GL context is current.

use crate::math::{self, M4, V3};
use crate::scene::Vertices;
use eframe::glow::{self, HasContext};
use std::collections::HashMap;
use std::sync::Arc;

// Streamlines: one screen-space quad (two triangles) per segment, without instancing (slow on
// some GPUs with millions of tiny instances). The points are read from a texture buffer: per
// point, x y z as float bits and the color as rgba8; alpha 0 marks the end of a streamline.
const LINE_VS: &str = r#"#version 330 core
//POINTS
uniform mat4 u_mvp; uniform vec2 u_vp; uniform float u_width;
out vec4 v_col; out vec3 v_world; out float v_side; out vec3 v_tan;
const int CORNER[6] = int[6](0, 1, 2, 2, 1, 3);
vec4 rgba(uint c) { return vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24)) / 255.0; }
void main() {
    int seg = gl_VertexID / 6;
    int corner = CORNER[gl_VertexID - seg * 6];
    uvec4 t0 = pt(seg);
    if ((t0.w >> 24) < 128u) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_col = vec4(0.0); v_world = vec3(0.0); v_side = 0.0; v_tan = vec3(1.0, 0.0, 0.0); return; }
    uvec4 t1 = pt(seg + 1);
    vec3 p0 = uintBitsToFloat(t0.xyz), p1 = uintBitsToFloat(t1.xyz);
    vec4 a = u_mvp * vec4(p0, 1.0);
    vec4 b = u_mvp * vec4(p1, 1.0);
    vec2 sa = a.xy / a.w * u_vp; vec2 sb = b.xy / b.w * u_vp;
    vec2 d = sb - sa; float l = length(d);
    d = l > 1e-6 ? d / l : vec2(1.0, 0.0);
    vec2 n = vec2(-d.y, d.x);
    bool end = corner >= 2;
    float side = (corner == 0 || corner == 2) ? -1.0 : 1.0;
    vec4 P = end ? b : a;
    P.xy += n * side * u_width / u_vp * P.w;
    gl_Position = P;
    v_col = vec4(rgba(end ? t1.w : t0.w).rgb, 1.0);
    v_world = end ? p1 : p0;
    v_side = side;
    v_tan = normalize(p1 - p0 + vec3(1e-9));
}"#;

const CLIP_FS: &str = r#"
uniform int u_clip_mode; uniform vec4 u_planes[3]; uniform int u_nplanes; uniform float u_half;
bool clipped(vec3 w) {
    if (u_clip_mode == 0 || u_nplanes == 0) return false;
    if (u_clip_mode == 1) {
        for (int i = 0; i < u_nplanes; i++) if (abs(dot(u_planes[i].xyz, w) - u_planes[i].w) <= u_half) return false;
        return true;
    }
    for (int i = 0; i < u_nplanes; i++) if (dot(u_planes[i].xyz, w) - u_planes[i].w < 0.0) return true;
    return false;
}
"#;

const LINE_FS: &str = r#"
in vec4 v_col; in vec3 v_world; in float v_side; in vec3 v_tan;
uniform float u_opacity; uniform vec3 u_light; uniform int u_flat; uniform vec4 u_solid;
out vec4 o;
void main() {
    if (clipped(v_world)) discard;
    if (u_solid.a > 0.0) { o = vec4(u_solid.rgb, u_opacity); return; }  // outline
    float s = clamp(1.0 - v_side * v_side, 0.0, 1.0);
    float tube = sqrt(s);
    float tl = dot(v_tan, u_light);
    float diff = sqrt(max(1.0 - tl * tl, 0.0));
    float shade = u_flat == 1 ? 1.0 : (0.35 + 0.65 * tube) * (0.55 + 0.45 * diff);
    o = vec4(v_col.rgb * shade, u_opacity);
}"#;

const MESH_VS: &str = r#"#version 330 core
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec4 col;
uniform mat4 u_mvp;
out vec3 v_world; out vec3 v_n; out vec4 v_col;
void main() { gl_Position = u_mvp * vec4(pos, 1.0); v_world = pos; v_n = nrm; v_col = col; }"#;

const MESH_FS: &str = r#"
in vec3 v_world; in vec3 v_n; in vec4 v_col;
uniform float u_opacity; uniform vec3 u_light; uniform vec3 u_eye_dir; uniform vec3 u_material; uniform vec4 u_solid;
out vec4 o;
void main() {
    if (clipped(v_world) || v_col.a < 0.5) discard;  // alpha 0: hidden class
    if (u_solid.a > 0.0) { o = vec4(u_solid.rgb, u_opacity); return; }  // edges
    vec3 n = normalize(v_n);
    if (!gl_FrontFacing) n = -n;
    float d = abs(dot(n, u_light));
    vec3 h = normalize(u_light + u_eye_dir);
    float sp = pow(max(abs(dot(n, h)), 0.0), 40.0) * u_material.z;
    o = vec4(v_col.rgb * (u_material.x + u_material.y * d) + vec3(sp), u_opacity);
}"#;

// Points (`style=points`): mesh vertices or streamline points, as discs or shaded spheres.
const POINT_VS: &str = r#"#version 330 core
layout(location=0) in vec3 pos; layout(location=2) in vec4 col;
uniform mat4 u_mvp; uniform float u_size;
out vec3 v_world; out vec4 v_col;
void main() { gl_Position = u_mvp * vec4(pos, 1.0); gl_PointSize = u_size; v_world = pos; v_col = vec4(col.rgb, 1.0); }"#;

const POINT_FS: &str = r#"
in vec3 v_world; in vec4 v_col;
uniform float u_opacity; uniform int u_spheres;
out vec4 o;
void main() {
    if (clipped(v_world)) discard;
    vec2 q = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    float shade = u_spheres == 1 ? 0.3 + 0.7 * sqrt(1.0 - r2) * clamp(0.6 - 0.4 * q.y + 0.4 * (1.0 - r2), 0.0, 1.2) : 1.0;
    o = vec4(v_col.rgb * shade, u_opacity);
}"#;

const SLICE_VS: &str = r#"#version 330 core
layout(location=0) in vec3 pos;
uniform mat4 u_mvp;
out vec3 v_world;
void main() { gl_Position = u_mvp * vec4(pos, 1.0); v_world = pos; }"#;

const SLICE_FS: &str = r#"#version 330 core
in vec3 v_world;
uniform mat4 u_inv; uniform vec3 u_dims;
uniform sampler3D u_vol; uniform sampler2D u_lut;
uniform vec2 u_win; uniform float u_opacity; uniform int u_rgba; uniform int u_hide;
out vec4 o;
void main() {
    vec3 ijk = (u_inv * vec4(v_world, 1.0)).xyz;
    vec3 tc = (ijk + 0.5) / u_dims;
    if (any(lessThan(tc, vec3(0.0))) || any(greaterThan(tc, vec3(1.0)))) discard;
    if (u_rgba == 1) {
        vec4 c = texture(u_vol, tc);
        if (u_hide == 1 && c.a < 0.01) discard;
        o = vec4(c.rgb, c.a * u_opacity);
        return;
    }
    float v = texture(u_vol, tc).r;
    if (u_hide == 1 && v <= u_win.x) discard;
    float t = clamp((v - u_win.x) / max(u_win.y - u_win.x, 1e-30), 0.0, 1.0);
    int n = textureSize(u_lut, 0).x;
    vec4 c = texelFetch(u_lut, ivec2(min(int(t * float(n)), n - 1), 0), 0);
    if (c.a < 0.5) discard;  // hidden class
    o = vec4(c.rgb, u_opacity);
}"#;

// Volume rendering: the back faces of the volume box; each fragment marches its ray from the
// eye (or the box entry) to the box exit, in texture coordinates.
const RAY_VS: &str = r#"#version 330 core
uniform mat4 u_mvp; uniform mat4 u_aff; uniform vec3 u_dims;
out vec3 v_world;
const int IDX[36] = int[36](0,2,1, 1,2,3, 4,5,6, 5,7,6, 0,1,4, 1,5,4, 2,6,3, 3,6,7, 0,4,2, 2,4,6, 1,3,5, 3,7,5);
void main() {
    int c = IDX[gl_VertexID];
    vec3 ijk = vec3(float(c & 1), float((c >> 1) & 1), float((c >> 2) & 1)) * u_dims - 0.5;
    vec4 w = u_aff * vec4(ijk, 1.0);
    v_world = w.xyz;
    gl_Position = u_mvp * w;
}"#;

const RAY_FS: &str = r#"#version 330 core
in vec3 v_world;
uniform mat4 u_inv; uniform vec3 u_dims; uniform vec3 u_eye;
uniform sampler3D u_vol; uniform sampler2D u_lut;
uniform vec2 u_win; uniform float u_opacity; uniform int u_mode;
out vec4 o;
vec4 lut(float v) {
    float t = clamp((v - u_win.x) / max(u_win.y - u_win.x, 1e-30), 0.0, 1.0);
    int n = textureSize(u_lut, 0).x;
    return texelFetch(u_lut, ivec2(min(int(t * float(n)), n - 1), 0), 0);
}
void main() {
    vec3 te = ((u_inv * vec4(u_eye, 1.0)).xyz + 0.5) / u_dims;
    vec3 tx = ((u_inv * vec4(v_world, 1.0)).xyz + 0.5) / u_dims;
    vec3 d = tx - te;
    vec3 inv = 1.0 / (d + vec3(1e-12));
    vec3 ta = -te * inv, tb = (vec3(1.0) - te) * inv;
    vec3 tmin = min(ta, tb), tmax = max(ta, tb);
    float t0 = max(max(max(tmin.x, tmin.y), tmin.z), 0.0);
    float t1 = min(min(tmax.x, tmax.y), tmax.z);
    if (t1 <= t0) discard;
    vec3 a = te + d * t0, b = te + d * t1;
    float len = length((b - a) * u_dims);
    int n = int(clamp(len * 1.5, 8.0, 768.0));
    if (u_mode == 0) {
        float mx = -1e30;
        for (int i = 0; i < n; i++) mx = max(mx, texture(u_vol, mix(a, b, (float(i) + 0.5) / float(n))).r);
        if (!(mx > u_win.x)) discard;
        vec4 c = lut(mx);
        if (c.a < 0.5) discard;
        o = vec4(c.rgb, u_opacity);
        return;
    }
    // compositing front to back; opacity grows with the value, per voxel crossed
    float step = len / float(n);
    vec4 acc = vec4(0.0);
    for (int i = 0; i < n && acc.a < 0.98; i++) {
        float v = texture(u_vol, mix(a, b, (float(i) + 0.5) / float(n))).r;
        float t = (v - u_win.x) / max(u_win.y - u_win.x, 1e-30);
        if (t <= 0.0) continue;
        vec4 c = lut(v);
        if (c.a < 0.5) continue;
        float al = 1.0 - pow(1.0 - clamp(t, 0.0, 1.0) * 0.25 * u_opacity, step);
        acc.rgb += (1.0 - acc.a) * al * c.rgb;
        acc.a += (1.0 - acc.a) * al;
    }
    if (acc.a < 0.003) discard;
    o = vec4(acc.rgb / acc.a, acc.a);
}"#;

/// A volume drawn by ray marching in the 3D view.
#[derive(Clone)]
pub struct VolRender {
    pub id: u64,
    pub affine: M4,
    pub inv: M4,
    pub dims: [usize; 3],
    pub window: (f32, f32),
    pub opacity: f32,
    /// 0: maximum intensity projection, 1: compositing.
    pub mode: i32,
}

pub enum Job {
    Vertices { id: u64, version: u64, data: Arc<Vertices> },
    Volume { id: u64, version: u64, dims: [usize; 3], data: VolData, nearest: bool },
    Lut { id: u64, lut: Vec<[u8; 4]> },
    Glyphs { key: (u64, usize), data: Option<Vertices> },
    Delete(u64),
}

pub enum VolData {
    Scalar(Vec<f32>),
    Rgba(Vec<[u8; 4]>),
}

struct Buffers {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: Option<glow::Buffer>,
    count: i32,
    /// Number of vertices (points style).
    nverts: i32,
    /// Streamlines: the vertex buffer seen as a texture buffer.
    tex: Option<glow::Texture>,
}

struct VolTex {
    tex: glow::Texture,
    lut: Option<glow::Texture>,
}

struct Progs {
    ray: glow::Program,
    ray_vao: glow::VertexArray,
    line: glow::Program,
    point: glow::Program,
    mesh: glow::Program,
    slice: glow::Program,
    quad_vao: glow::VertexArray,
    quad_vbo: glow::Buffer,
}

#[derive(Default)]
pub struct Gpu {
    progs: Option<Progs>,
    bufs: HashMap<u64, (u64, Buffers)>,
    vols: HashMap<u64, (u64, VolTex)>,
    glyphs: HashMap<(u64, usize), Buffers>,
    pub jobs: Vec<Job>,
    pub error: Option<String>,
    /// GL_VENDOR / GL_RENDERER of the context.
    pub renderer: Option<String>,
    /// Pixels read back after drawing a view (for GIF export): (width, height, RGBA rows bottom-up).
    pub captured: Option<(usize, usize, Vec<u8>)>,
    /// GPU timer of the 3D view, and the segments drawn in the frame being measured.
    timer: Option<glow::Query>,
    timer_pending: Option<u64>,
    /// Measured cost of a streamline segment in the 3D view (ns; 0 until known).
    pub ns_per_segment: f64,
    /// OpenGL ES context (Android): no timer queries, no wireframe, float textures may not
    /// be filterable.
    pub gles: bool,
    float_linear: bool,
}

/// Clip planes: mode 0 none, 1 slab (keep within `half` of any plane), 2 keep the positive side of all.
#[derive(Clone, Copy, Default)]
pub struct Clip {
    pub mode: i32,
    pub planes: [[f32; 4]; 3],
    pub n: i32,
    pub half: f32,
}

/// How a mesh or a tractogram is drawn beyond its colors.
#[derive(Clone, Copy, Default)]
pub struct Look {
    pub wireframe: bool,
    /// Points of this size (pixels), shaded as spheres when the flag is set.
    pub points: Option<(f32, bool)>,
    /// Mesh edges over the surface.
    pub edges: Option<[f32; 3]>,
    /// Streamline outline: color, extra width.
    pub outline: Option<([f32; 3], f32)>,
    /// Ambient, diffuse, specular.
    pub material: Option<[f32; 3]>,
}

#[derive(Clone)]
pub enum Item {
    Lines { id: u64, opacity: f32, width: f32, look: Look },
    Mesh { id: u64, opacity: f32, look: Look },
    Glyphs { key: (u64, usize) },
    /// Streamline pieces extracted for a 2D view (key: layer, 10 + axis).
    SubLines { key: (u64, usize), opacity: f32, width: f32 },
}

#[derive(Clone)]
pub struct Slice {
    pub id: u64,
    pub inv: M4,
    pub dims: [usize; 3],
    pub window: (f32, f32),
    pub opacity: f32,
    pub hide: bool,
    pub rgba: bool,
    /// Quad corners (world).
    pub quad: [V3; 4],
}

/// Everything needed to draw one view.
#[derive(Clone)]
pub struct ViewFrame {
    pub view: M4,
    pub proj: M4,
    pub bg: [f32; 3],
    pub clip: Clip,
    pub items: Vec<Item>,
    pub slices: Vec<Slice>,
    /// Volumes drawn by ray marching (3D view).
    pub volumes: Vec<VolRender>,
    /// 2D view: slices first, without depth test, under the objects.
    pub slices_under: bool,
    pub capture: bool,
    /// Ambient light of meshes (2D views use a high value: cut surfaces are seen edge-on).
    pub ambient: f32,
    /// Level of detail: at most this many streamline segments per layer (None: all).
    pub max_segments: Option<usize>,
}

const GLES_HEADER: &str = "#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler3D;
precision highp usampler2D;";

/// Streamline points (16 bytes each) as seen by LINE_VS: a texture buffer on desktop GL, a 2D
/// integer texture of `PTS_W` columns on OpenGL ES (texture buffers need ES 3.2, which phones
/// and emulators do not all have).
const PTS_BUFFER: &str = "uniform usamplerBuffer u_pts;\nuvec4 pt(int i) { return texelFetch(u_pts, i); }";
const PTS_2D: &str = "uniform usampler2D u_pts;\nuvec4 pt(int i) { return texelFetch(u_pts, ivec2(i & 2047, i >> 11), 0); }";
const PTS_W: usize = 2048;

unsafe fn compile(gl: &glow::Context, vs: &str, fs: &str) -> Result<glow::Program, String> {
    unsafe {
        let p = gl.create_program()?;
        for (ty, src) in [(glow::VERTEX_SHADER, vs), (glow::FRAGMENT_SHADER, fs)] {
            let s = gl.create_shader(ty)?;
            // OpenGL ES (Android): GLSL ES 3.00, explicit precisions
            let src = if gl.version().is_embedded { src.replacen("#version 330 core", GLES_HEADER, 1) } else { src.to_string() };
            gl.shader_source(s, &src);
            gl.compile_shader(s);
            if !gl.get_shader_compile_status(s) {
                return Err(format!("shader: {}", gl.get_shader_info_log(s)));
            }
            gl.attach_shader(p, s);
        }
        gl.link_program(p);
        if !gl.get_program_link_status(p) {
            return Err(format!("link: {}", gl.get_program_info_log(p)));
        }
        Ok(p)
    }
}

fn fs(body: &str) -> String {
    format!("#version 330 core\n{CLIP_FS}\n{body}")
}

impl Gpu {
    unsafe fn init(&mut self, gl: &glow::Context) -> Result<(), String> {
        unsafe {
            self.gles = gl.version().is_embedded;
            self.float_linear = !self.gles || gl.supported_extensions().contains("GL_OES_texture_float_linear");
            let line_vs = LINE_VS.replace("//POINTS", if self.gles { PTS_2D } else { PTS_BUFFER });
            let line = compile(gl, &line_vs, &fs(LINE_FS))?;
            let mesh = compile(gl, MESH_VS, &fs(MESH_FS))?;
            let point = compile(gl, POINT_VS, &fs(POINT_FS))?;
            let ray = compile(gl, RAY_VS, RAY_FS)?;
            let ray_vao = gl.create_vertex_array()?;
            if !self.gles {
                gl.enable(glow::PROGRAM_POINT_SIZE);
            }
            let slice = compile(gl, SLICE_VS, SLICE_FS)?;
            let quad_vao = gl.create_vertex_array()?;
            let quad_vbo = gl.create_buffer()?;
            gl.bind_vertex_array(Some(quad_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad_vbo));
            gl.buffer_data_size(glow::ARRAY_BUFFER, 48, glow::DYNAMIC_DRAW);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, 12, 0);
            gl.bind_vertex_array(None);
            self.progs = Some(Progs { ray, ray_vao, line, point, mesh, slice, quad_vao, quad_vbo });
            let r = format!("{} — {}", gl.get_parameter_string(glow::VENDOR), gl.get_parameter_string(glow::RENDERER));
            if std::env::var_os("TV_PROFILE").is_some() {
                eprintln!("OpenGL: {r}");
            }
            #[cfg(target_os = "android")]
            crate::android::log(&format!("OpenGL: {r} | {} | {:?}", gl.get_parameter_string(glow::VERSION), gl.version()));
            self.renderer = Some(r);
            Ok(())
        }
    }

    unsafe fn upload_vertices(gl: &glow::Context, data: &Vertices) -> Result<Option<Buffers>, String> {
        unsafe {
            match data {
                Vertices::Lines(v) => {
                    if v.len() < 32 {
                        return Ok(None);
                    }
                    let vao = gl.create_vertex_array()?;
                    let vbo = gl.create_buffer()?;
                    gl.bind_vertex_array(Some(vao));
                    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                    gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, v, glow::STATIC_DRAW);
                    // as vertex attributes too, for the points style: pos(3 f32) + rgba8
                    gl.enable_vertex_attrib_array(0);
                    gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, 16, 0);
                    gl.enable_vertex_attrib_array(2);
                    gl.vertex_attrib_pointer_f32(2, 4, glow::UNSIGNED_BYTE, true, 16, 12);
                    gl.bind_vertex_array(None);
                    gl.bind_buffer(glow::ARRAY_BUFFER, None);
                    let tex = gl.create_texture()?;
                    if gl.version().is_embedded {
                        // rows of PTS_W points, the last one padded
                        let n = v.len() / 16;
                        let rows = n.div_ceil(PTS_W);
                        let mut padded = v.to_vec();
                        padded.resize(rows * PTS_W * 16, 0);
                        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                        for (k, f) in [(glow::TEXTURE_MIN_FILTER, glow::NEAREST), (glow::TEXTURE_MAG_FILTER, glow::NEAREST)] {
                            gl.tex_parameter_i32(glow::TEXTURE_2D, k, f as i32);
                        }
                        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                        gl.tex_image_2d(
                            glow::TEXTURE_2D, 0, glow::RGBA32UI as i32, PTS_W as i32, rows as i32, 0,
                            glow::RGBA_INTEGER, glow::UNSIGNED_INT, glow::PixelUnpackData::Slice(Some(&padded)),
                        );
                        gl.bind_texture(glow::TEXTURE_2D, None);
                    } else {
                        gl.bind_texture(glow::TEXTURE_BUFFER, Some(tex));
                        gl.tex_buffer(glow::TEXTURE_BUFFER, glow::RGBA32UI, Some(vbo));
                        gl.bind_texture(glow::TEXTURE_BUFFER, None);
                    }
                    Ok(Some(Buffers { vao, vbo, ebo: None, count: (v.len() / 16 - 1) as i32, nverts: (v.len() / 16) as i32, tex: Some(tex) }))
                }
                Vertices::Mesh { verts, indices } => {
                    if verts.is_empty() {
                        return Ok(None);
                    }
                    let vao = gl.create_vertex_array()?;
                    let vbo = gl.create_buffer()?;
                    gl.bind_vertex_array(Some(vao));
                    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                    gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, verts, glow::STATIC_DRAW);
                    gl.enable_vertex_attrib_array(0);
                    gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, 28, 0);
                    gl.enable_vertex_attrib_array(1);
                    gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, 28, 12);
                    gl.enable_vertex_attrib_array(2);
                    gl.vertex_attrib_pointer_f32(2, 4, glow::UNSIGNED_BYTE, true, 28, 24);
                    let (ebo, count) = if indices.is_empty() {
                        (None, (verts.len() / 28) as i32)
                    } else {
                        let ebo = gl.create_buffer()?;
                        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
                        let bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
                        gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, &bytes, glow::STATIC_DRAW);
                        (Some(ebo), indices.len() as i32)
                    };
                    gl.bind_vertex_array(None);
                    gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
                    Ok(Some(Buffers { vao, vbo, ebo, count, nverts: (verts.len() / 28) as i32, tex: None }))
                }
                Vertices::Volume => Ok(None),
            }
        }
    }

    unsafe fn free(gl: &glow::Context, b: Buffers) {
        unsafe {
            gl.delete_vertex_array(b.vao);
            gl.delete_buffer(b.vbo);
            if let Some(e) = b.ebo {
                gl.delete_buffer(e);
            }
            if let Some(t) = b.tex {
                gl.delete_texture(t);
            }
        }
    }

    unsafe fn run_jobs(&mut self, gl: &glow::Context) -> Result<(), String> {
        unsafe {
            for job in std::mem::take(&mut self.jobs) {
                match job {
                    Job::Vertices { id, version, data } => {
                        if let Some((_, old)) = self.bufs.remove(&id) {
                            Self::free(gl, old);
                        }
                        if let Some(b) = Self::upload_vertices(gl, &data)? {
                            self.bufs.insert(id, (version, b));
                        }
                    }
                    Job::Glyphs { key, data } => {
                        if let Some(old) = self.glyphs.remove(&key) {
                            Self::free(gl, old);
                        }
                        if let Some(d) = data {
                            if let Some(b) = Self::upload_vertices(gl, &d)? {
                                self.glyphs.insert(key, b);
                            }
                        }
                    }
                    Job::Volume { id, version, dims, data, nearest } => {
                        let old_lut = self.vols.remove(&id).map(|(_, v)| {
                            gl.delete_texture(v.tex);
                            v.lut
                        });
                        let tex = gl.create_texture()?;
                        gl.bind_texture(glow::TEXTURE_3D, Some(tex));
                        let scalar = matches!(data, VolData::Scalar(_));
                        let filt = if nearest || (scalar && !self.float_linear) { glow::NEAREST } else { glow::LINEAR } as i32;
                        gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_MIN_FILTER, filt);
                        gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_MAG_FILTER, filt);
                        for w in [glow::TEXTURE_WRAP_S, glow::TEXTURE_WRAP_T, glow::TEXTURE_WRAP_R] {
                            gl.tex_parameter_i32(glow::TEXTURE_3D, w, glow::CLAMP_TO_EDGE as i32);
                        }
                        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                        let (w, h, d) = (dims[0] as i32, dims[1] as i32, dims[2] as i32);
                        match &data {
                            VolData::Scalar(v) => {
                                let bytes: &[u8] = std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4);
                                gl.tex_image_3d(glow::TEXTURE_3D, 0, glow::R32F as i32, w, h, d, 0, glow::RED, glow::FLOAT, glow::PixelUnpackData::Slice(Some(bytes)));
                            }
                            VolData::Rgba(v) => {
                                let bytes: &[u8] = std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4);
                                gl.tex_image_3d(glow::TEXTURE_3D, 0, glow::RGBA8 as i32, w, h, d, 0, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(bytes)));
                            }
                        }
                        gl.bind_texture(glow::TEXTURE_3D, None);
                        self.vols.insert(id, (version, VolTex { tex, lut: old_lut.flatten() }));
                    }
                    Job::Lut { id, lut } => {
                        if let Some((_, v)) = self.vols.get_mut(&id) {
                            let t = match v.lut {
                                Some(t) => t,
                                None => {
                                    let t = gl.create_texture()?;
                                    v.lut = Some(t);
                                    t
                                }
                            };
                            gl.bind_texture(glow::TEXTURE_2D, Some(t));
                            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32);
                            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::NEAREST as i32);
                            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
                            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
                            let bytes: Vec<u8> = lut.iter().flatten().copied().collect();
                            gl.tex_image_2d(glow::TEXTURE_2D, 0, glow::RGBA8 as i32, lut.len() as i32, 1, 0, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(&bytes)));
                            gl.bind_texture(glow::TEXTURE_2D, None);
                        }
                    }
                    Job::Delete(id) => {
                        if let Some((_, b)) = self.bufs.remove(&id) {
                            Self::free(gl, b);
                        }
                        if let Some((_, v)) = self.vols.remove(&id) {
                            gl.delete_texture(v.tex);
                            if let Some(l) = v.lut {
                                gl.delete_texture(l);
                            }
                        }
                        let keys: Vec<_> = self.glyphs.keys().filter(|k| k.0 == id).copied().collect();
                        for k in keys {
                            if let Some(b) = self.glyphs.remove(&k) {
                                Self::free(gl, b);
                            }
                        }
                    }
                }
            }
            Ok(())
        }
    }


    pub fn paint(&mut self, gl: &glow::Context, f: &ViewFrame, vp_px: [f32; 2]) {
        unsafe {
            if self.progs.is_none() {
                if let Err(e) = self.init(gl) {
                    #[cfg(target_os = "android")]
                    crate::android::log(&format!("OpenGL init: {e} | {} | {:?} | tbo ext {}", gl.get_parameter_string(glow::VERSION), gl.version(), gl.supported_extensions().iter().filter(|x| x.contains("texture_buffer")).cloned().collect::<Vec<_>>().join(",")));
                    self.error = Some(e);
                    return;
                }
            }
            if let Err(e) = self.run_jobs(gl) {
                self.error = Some(e);
            }
            // GPU time of the 3D view, read back one or more frames later (no stall)
            let mut timing = false;
            if !f.slices_under && !self.gles {
                if let (Some(q), Some(segs)) = (self.timer, self.timer_pending) {
                    if gl.get_query_parameter_u32(q, glow::QUERY_RESULT_AVAILABLE) != 0 {
                        let ns = gl.get_query_parameter_u64(q, glow::QUERY_RESULT) as f64;
                        self.timer_pending = None;
                        if std::env::var_os("TV_PROFILE").is_some() {
                            eprintln!("gpu 3D: {:.1} ms for {} segments", ns * 1e-6, segs);
                        }
                        if segs > 100_000 {
                            let v = ns / segs as f64;
                            self.ns_per_segment = if self.ns_per_segment > 0.0 { 0.6 * self.ns_per_segment + 0.4 * v } else { v };
                        }
                    }
                }
                if self.timer_pending.is_none() {
                    if self.timer.is_none() {
                        self.timer = gl.create_query().ok();
                    }
                    if let Some(q) = self.timer {
                        gl.begin_query(glow::TIME_ELAPSED, q);
                        timing = true;
                    }
                }
            }
            let mut drawn = 0u64;
            let p = self.progs.as_ref().unwrap();
            gl.enable(glow::SCISSOR_TEST);
            gl.clear_color(f.bg[0], f.bg[1], f.bg[2], 1.0);
            gl.clear_depth_f32(1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            gl.enable(glow::BLEND);
            gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA, glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            gl.disable(glow::CULL_FACE);
            let mvp = math::mul(&f.proj, &f.view);
            let mvp_gl = math::to_gl(&mvp);
            // eye direction (towards the viewer) in world space: third row of the view matrix
            let eye = [f.view[2][0] as f32, f.view[2][1] as f32, f.view[2][2] as f32];

            let set_clip = |prog: glow::Program, clip: &Clip| {
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_clip_mode").as_ref(), clip.mode);
                gl.uniform_1_i32(gl.get_uniform_location(prog, "u_nplanes").as_ref(), clip.n);
                gl.uniform_1_f32(gl.get_uniform_location(prog, "u_half").as_ref(), clip.half);
                let flat: Vec<f32> = clip.planes.iter().flatten().copied().collect();
                gl.uniform_4_f32_slice(gl.get_uniform_location(prog, "u_planes").as_ref(), &flat);
            };

            let draw_slices = |depth: bool| {
                gl.use_program(Some(p.slice));
                gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(p.slice, "u_mvp").as_ref(), false, &mvp_gl);
                gl.uniform_1_i32(gl.get_uniform_location(p.slice, "u_vol").as_ref(), 0);
                gl.uniform_1_i32(gl.get_uniform_location(p.slice, "u_lut").as_ref(), 1);
                if depth {
                    gl.enable(glow::DEPTH_TEST);
                    gl.depth_func(glow::LEQUAL);
                    gl.enable(glow::POLYGON_OFFSET_FILL);
                } else {
                    gl.disable(glow::DEPTH_TEST);
                }
                gl.bind_vertex_array(Some(p.quad_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(p.quad_vbo));
                for (k, s) in f.slices.iter().enumerate() {
                    let Some((_, vt)) = self.vols.get(&s.id) else { continue };
                    gl.polygon_offset(1.0, 4.0 * (f.slices.len() - k) as f32);
                    gl.active_texture(glow::TEXTURE0);
                    gl.bind_texture(glow::TEXTURE_3D, Some(vt.tex));
                    gl.active_texture(glow::TEXTURE1);
                    gl.bind_texture(glow::TEXTURE_2D, vt.lut);
                    gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(p.slice, "u_inv").as_ref(), false, &math::to_gl(&s.inv));
                    gl.uniform_3_f32(gl.get_uniform_location(p.slice, "u_dims").as_ref(), s.dims[0] as f32, s.dims[1] as f32, s.dims[2] as f32);
                    gl.uniform_2_f32(gl.get_uniform_location(p.slice, "u_win").as_ref(), s.window.0, s.window.1);
                    gl.uniform_1_f32(gl.get_uniform_location(p.slice, "u_opacity").as_ref(), s.opacity);
                    gl.uniform_1_i32(gl.get_uniform_location(p.slice, "u_rgba").as_ref(), s.rgba as i32);
                    gl.uniform_1_i32(gl.get_uniform_location(p.slice, "u_hide").as_ref(), s.hide as i32);
                    let q = [s.quad[0], s.quad[1], s.quad[3], s.quad[2]]; // strip order
                    let bytes: Vec<u8> = q.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
                    gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, &bytes);
                    gl.depth_mask(s.opacity >= 0.99 && depth);
                    gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
                }
                gl.depth_mask(true);
                gl.disable(glow::POLYGON_OFFSET_FILL);
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_3D, None);
                gl.active_texture(glow::TEXTURE1);
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.active_texture(glow::TEXTURE0);
            };

            if f.slices_under {
                draw_slices(false);
            }
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);

            // opaque first, translucent after (no depth writes)
            for pass in 0..2 {
                for it in &f.items {
                    let (opacity, translucent) = match it {
                        Item::Lines { opacity, .. } | Item::Mesh { opacity, .. } | Item::SubLines { opacity, .. } => (*opacity, *opacity < 0.99),
                        Item::Glyphs { .. } => (1.0, false),
                    };
                    if (pass == 1) != translucent {
                        continue;
                    }
                    gl.depth_mask(!translucent);
                    match it {
                        Item::Lines { .. } | Item::SubLines { .. } => {
                            let (b, width, look) = match it {
                                Item::Lines { id, width, look, .. } => (self.bufs.get(id).map(|b| &b.1), width, *look),
                                Item::SubLines { key, width, .. } => (self.glyphs.get(key), width, Look::default()),
                                _ => unreachable!(),
                            };
                            let Some(b) = b else { continue };
                            if let Some((size, spheres)) = look.points {
                                self.draw_points(gl, p, b, &mvp_gl, opacity, size, spheres, &f.clip, &set_clip);
                                continue;
                            }
                            gl.use_program(Some(p.line));
                            set_clip(p.line, &f.clip);
                            gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(p.line, "u_mvp").as_ref(), false, &mvp_gl);
                            gl.uniform_2_f32(gl.get_uniform_location(p.line, "u_vp").as_ref(), vp_px[0], vp_px[1]);
                            gl.uniform_1_f32(gl.get_uniform_location(p.line, "u_width").as_ref(), *width);
                            gl.uniform_1_f32(gl.get_uniform_location(p.line, "u_opacity").as_ref(), opacity);
                            gl.uniform_3_f32(gl.get_uniform_location(p.line, "u_light").as_ref(), eye[0], eye[1], eye[2]);
                            gl.uniform_1_i32(gl.get_uniform_location(p.line, "u_flat").as_ref(), (*width < 1.5) as i32);
                            gl.uniform_1_i32(gl.get_uniform_location(p.line, "u_pts").as_ref(), 2);
                            gl.active_texture(glow::TEXTURE2);
                            gl.bind_texture(if self.gles { glow::TEXTURE_2D } else { glow::TEXTURE_BUFFER }, b.tex);
                            gl.active_texture(glow::TEXTURE0);
                            gl.bind_vertex_array(Some(b.vao));
                            let n = f.max_segments.map(|m| (m as i32).min(b.count)).unwrap_or(b.count);
                            drawn += n as u64;
                            let solid = gl.get_uniform_location(p.line, "u_solid");
                            if let Some((c, extra)) = look.outline {
                                // wider, solid color, pushed back: shows around the streamlines
                                gl.uniform_1_f32(gl.get_uniform_location(p.line, "u_width").as_ref(), *width + extra.max(0.0));
                                gl.uniform_4_f32(solid.as_ref(), c[0], c[1], c[2], 1.0);
                                gl.enable(glow::POLYGON_OFFSET_FILL);
                                gl.polygon_offset(2.0, 8.0);
                                gl.draw_arrays(glow::TRIANGLES, 0, 6 * n);
                                gl.disable(glow::POLYGON_OFFSET_FILL);
                                gl.uniform_1_f32(gl.get_uniform_location(p.line, "u_width").as_ref(), *width);
                            }
                            gl.uniform_4_f32(solid.as_ref(), 0.0, 0.0, 0.0, 0.0);
                            gl.draw_arrays(glow::TRIANGLES, 0, 6 * n);
                        }
                        Item::Mesh { id, look, .. } => {
                            let Some((_, b)) = self.bufs.get(id) else { continue };
                            if let Some((size, spheres)) = look.points {
                                self.draw_points(gl, p, b, &mvp_gl, opacity, size, spheres, &f.clip, &set_clip);
                                continue;
                            }
                            let material = look.material.unwrap_or([f.ambient, 1.0 - f.ambient, 0.25]);
                            self.draw_mesh(gl, p, b, &mvp_gl, eye, opacity, look.wireframe, look.edges, &f.clip, &set_clip, material);
                        }
                        Item::Glyphs { key } => {
                            let Some(b) = self.glyphs.get(key) else { continue };
                            let no_clip = Clip::default();
                            let a = f.ambient.min(0.35);
                            self.draw_mesh(gl, p, b, &mvp_gl, eye, 1.0, false, None, &no_clip, &set_clip, [a, 1.0 - a, 0.25]);
                        }
                    }
                }
            }
            gl.depth_mask(true);
            if !f.slices_under {
                draw_slices(true);
            }
            if !f.volumes.is_empty() {
                // eye position: inverse of the view matrix
                let iv = math::invert(&f.view);
                let eye_w = [iv[0][3] as f32, iv[1][3] as f32, iv[2][3] as f32];
                gl.use_program(Some(p.ray));
                gl.bind_vertex_array(Some(p.ray_vao));
                gl.enable(glow::CULL_FACE);
                gl.cull_face(glow::FRONT);
                gl.enable(glow::DEPTH_TEST);
                gl.depth_func(glow::LEQUAL);
                gl.depth_mask(false);
                let u = |n: &str| gl.get_uniform_location(p.ray, n);
                gl.uniform_matrix_4_f32_slice(u("u_mvp").as_ref(), false, &mvp_gl);
                gl.uniform_3_f32(u("u_eye").as_ref(), eye_w[0], eye_w[1], eye_w[2]);
                gl.uniform_1_i32(u("u_vol").as_ref(), 0);
                gl.uniform_1_i32(u("u_lut").as_ref(), 1);
                for v in &f.volumes {
                    let Some((_, vt)) = self.vols.get(&v.id) else { continue };
                    if vt.lut.is_none() {
                        continue;
                    }
                    gl.active_texture(glow::TEXTURE0);
                    gl.bind_texture(glow::TEXTURE_3D, Some(vt.tex));
                    gl.active_texture(glow::TEXTURE1);
                    gl.bind_texture(glow::TEXTURE_2D, vt.lut);
                    gl.uniform_matrix_4_f32_slice(u("u_aff").as_ref(), false, &math::to_gl(&v.affine));
                    gl.uniform_matrix_4_f32_slice(u("u_inv").as_ref(), false, &math::to_gl(&v.inv));
                    gl.uniform_3_f32(u("u_dims").as_ref(), v.dims[0] as f32, v.dims[1] as f32, v.dims[2] as f32);
                    gl.uniform_2_f32(u("u_win").as_ref(), v.window.0, v.window.1);
                    gl.uniform_1_f32(u("u_opacity").as_ref(), v.opacity);
                    gl.uniform_1_i32(u("u_mode").as_ref(), v.mode);
                    gl.draw_arrays(glow::TRIANGLES, 0, 36);
                }
                gl.active_texture(glow::TEXTURE1);
                gl.bind_texture(glow::TEXTURE_2D, None);
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_3D, None);
                gl.disable(glow::CULL_FACE);
                gl.depth_mask(true);
            }
            gl.bind_vertex_array(None);
            gl.disable(glow::DEPTH_TEST);
            if f.capture {
                let mut vp = [0i32; 4];
                gl.get_parameter_i32_slice(glow::VIEWPORT, &mut vp);
                let (w, h) = (vp[2].max(1) as usize, vp[3].max(1) as usize);
                let mut px = vec![0u8; w * h * 4];
                gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
                gl.read_pixels(vp[0], vp[1], vp[2], vp[3], glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut px)));
                self.captured = Some((w, h, px));
            }
            if timing {
                gl.end_query(glow::TIME_ELAPSED);
                self.timer_pending = Some(drawn);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_mesh(
        &self,
        gl: &glow::Context,
        p: &Progs,
        b: &Buffers,
        mvp_gl: &[f32; 16],
        eye: [f32; 3],
        opacity: f32,
        wireframe: bool,
        edges: Option<[f32; 3]>,
        clip: &Clip,
        set_clip: &dyn Fn(glow::Program, &Clip),
        material: [f32; 3],
    ) {
        unsafe {
            gl.use_program(Some(p.mesh));
            set_clip(p.mesh, clip);
            gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(p.mesh, "u_mvp").as_ref(), false, mvp_gl);
            gl.uniform_1_f32(gl.get_uniform_location(p.mesh, "u_opacity").as_ref(), opacity);
            gl.uniform_3_f32(gl.get_uniform_location(p.mesh, "u_light").as_ref(), eye[0], eye[1], eye[2]);
            gl.uniform_3_f32(gl.get_uniform_location(p.mesh, "u_eye_dir").as_ref(), eye[0], eye[1], eye[2]);
            gl.uniform_3_f32(gl.get_uniform_location(p.mesh, "u_material").as_ref(), material[0], material[1], material[2]);
            let solid = gl.get_uniform_location(p.mesh, "u_solid");
            gl.uniform_4_f32(solid.as_ref(), 0.0, 0.0, 0.0, 0.0);
            gl.bind_vertex_array(Some(b.vao));
            let draw = || {
                if b.ebo.is_some() {
                    gl.draw_elements(glow::TRIANGLES, b.count, glow::UNSIGNED_INT, 0);
                } else {
                    gl.draw_arrays(glow::TRIANGLES, 0, b.count);
                }
            };
            // OpenGL ES has no polygon mode: no wireframe, no edges
            let wireframe = wireframe && !self.gles;
            let edges = edges.filter(|_| !self.gles);
            if wireframe {
                gl.polygon_mode(glow::FRONT_AND_BACK, glow::LINE);
                draw();
                gl.polygon_mode(glow::FRONT_AND_BACK, glow::FILL);
                return;
            }
            if edges.is_some() {
                gl.enable(glow::POLYGON_OFFSET_FILL);
                gl.polygon_offset(1.0, 2.0);
            }
            draw();
            if let Some(c) = edges {
                gl.disable(glow::POLYGON_OFFSET_FILL);
                gl.uniform_4_f32(solid.as_ref(), c[0], c[1], c[2], 1.0);
                gl.polygon_mode(glow::FRONT_AND_BACK, glow::LINE);
                draw();
                gl.polygon_mode(glow::FRONT_AND_BACK, glow::FILL);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_points(
        &self,
        gl: &glow::Context,
        p: &Progs,
        b: &Buffers,
        mvp_gl: &[f32; 16],
        opacity: f32,
        size: f32,
        spheres: bool,
        clip: &Clip,
        set_clip: &dyn Fn(glow::Program, &Clip),
    ) {
        unsafe {
            gl.use_program(Some(p.point));
            set_clip(p.point, clip);
            gl.uniform_matrix_4_f32_slice(gl.get_uniform_location(p.point, "u_mvp").as_ref(), false, mvp_gl);
            gl.uniform_1_f32(gl.get_uniform_location(p.point, "u_opacity").as_ref(), opacity);
            gl.uniform_1_f32(gl.get_uniform_location(p.point, "u_size").as_ref(), size);
            gl.uniform_1_i32(gl.get_uniform_location(p.point, "u_spheres").as_ref(), spheres as i32);
            gl.bind_vertex_array(Some(b.vao));
            gl.draw_arrays(glow::POINTS, 0, b.nverts);
        }
    }
}
