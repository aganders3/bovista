//! Scene graph for managing and rendering collections of visual objects.
//!
//! The [`Scene`] is a container that manages multiple visual objects and coordinates
//! their preparation and rendering. It handles platform-specific threading models
//! (`Arc<Mutex>` on native, `Rc<RefCell>` on WASM).

use crate::visual::{CameraInfo, Visual};
use std::borrow::Cow;

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};

#[cfg(target_arch = "wasm32")]
use std::rc::Rc;
#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;

/// Platform-appropriate reference type for visual objects (thread-safe on native)
#[cfg(not(target_arch = "wasm32"))]
type VisualRef = Arc<Mutex<dyn Visual>>;

/// Platform-appropriate reference type for visual objects (single-threaded on WASM)
#[cfg(target_arch = "wasm32")]
type VisualRef = Rc<RefCell<dyn Visual>>;

/// Part of the canvas, in physical pixels from its top left corner.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Viewport {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Viewport {
    fn fits(&self, (width, height): (u32, u32)) -> bool {
        self.width > 0
            && self.height > 0
            && self.x.checked_add(self.width).is_some_and(|right| right <= width)
            && self.y.checked_add(self.height).is_some_and(|bottom| bottom <= height)
    }

    fn apply(&self, render_pass: &mut wgpu::RenderPass) {
        render_pass.set_viewport(
            self.x as f32, self.y as f32, self.width as f32, self.height as f32, 0.0, 1.0,
        );
        render_pass.set_scissor_rect(self.x, self.y, self.width, self.height);
    }
}

struct Entry {
    visual: VisualRef,
    /// `None` for the whole canvas.
    viewport: Option<Viewport>,
}

impl Entry {
    /// What the camera looks like to this visual.
    fn camera_info<'a>(&self, whole: &'a CameraInfo) -> Cow<'a, CameraInfo> {
        match self.viewport {
            None => Cow::Borrowed(whole),
            Some(Viewport { width, height, .. }) => Cow::Owned(CameraInfo {
                viewport_width: width,
                viewport_height: height,
                ..whole.clone()
            }),
        }
    }
}

/// A scene contains a collection of visual objects to be rendered.
///
/// The scene manages the lifetime of all visual objects and coordinates their
/// preparation (updating GPU buffers) and rendering phases. Visuals are stored
/// in insertion order and rendered in that same order.
///
/// # Platform Differences
///
/// On native platforms, visuals are stored in `Arc<Mutex<>>` for thread-safety.
/// On WASM, where threads aren't available, `Rc<RefCell<>>` is used instead.
///
/// # Example
///
/// ```ignore
/// use bovista::Scene;
/// use std::sync::{Arc, Mutex};
///
/// let mut scene = Scene::new();
///
/// // Add a visual (wrapped for the scene's interior mutability).
/// let index = scene.add(Arc::new(Mutex::new(points)));
///
/// // Per frame: prepare (updates GPU buffers) then render.
/// scene.prepare(&device, &queue, &camera_info);
/// scene.render(&mut render_pass);
///
/// // Remove a visual by its insertion index.
/// scene.remove(index);
/// ```
pub struct Scene {
    visuals: Vec<Entry>,
    /// Size of the canvas, as of the last `prepare`.
    canvas_size: (u32, u32),
}

impl Scene {
    pub fn new() -> Self {
        Self {
            visuals: Vec::new(),
            canvas_size: (0, 0),
        }
    }

    /// Returns an index that can be used to remove the visual later
    pub fn add(&mut self, visual: VisualRef) -> usize {
        self.push(visual, None)
    }

    /// Like [`add`](Self::add), but draw the visual in part of the canvas only.
    ///
    /// The scene has one camera, whose image fills each viewport, so viewports
    /// should have its aspect ratio. A visual can be in several viewports of
    /// the same size. It isn't drawn where the viewport is empty or reaches
    /// outside of the canvas.
    pub fn add_in_viewport(&mut self, visual: VisualRef, viewport: Viewport) -> usize {
        self.push(visual, Some(viewport))
    }

    fn push(&mut self, visual: VisualRef, viewport: Option<Viewport>) -> usize {
        self.visuals.push(Entry { visual, viewport });
        self.visuals.len() - 1
    }

    /// Point the render pass at an entry's viewport. Returns false if the entry
    /// can't be drawn.
    fn enter_viewport(
        &self,
        entry: &Entry,
        current: &mut Option<Viewport>,
        render_pass: &mut wgpu::RenderPass,
    ) -> bool {
        if entry.viewport.is_some_and(|v| !v.fits(self.canvas_size)) {
            return false;
        }
        if entry.viewport != *current {
            let (width, height) = self.canvas_size;
            entry.viewport.unwrap_or(Viewport { x: 0, y: 0, width, height }).apply(render_pass);
            *current = entry.viewport;
        }
        true
    }

    pub fn remove(&mut self, index: usize) -> Option<VisualRef> {
        if index < self.visuals.len() {
            Some(self.visuals.remove(index).visual)
        } else {
            None
        }
    }

    /// Get the number of visuals in the scene
    pub fn len(&self) -> usize {
        self.visuals.len()
    }

    /// Check if the scene is empty
    pub fn is_empty(&self) -> bool {
        self.visuals.is_empty()
    }

    /// Clear all visuals from the scene
    pub fn clear(&mut self) {
        self.visuals.clear();
    }

    /// Get an iterator over all visuals in the scene
    pub fn iter(&self) -> impl Iterator<Item = &VisualRef> {
        self.visuals.iter().map(|entry| &entry.visual)
    }

    /// Get a mutable iterator over all visuals in the scene
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut VisualRef> {
        self.visuals.iter_mut().map(|entry| &mut entry.visual)
    }

    /// Prepare all visuals in the scene for rendering
    #[cfg(not(target_arch = "wasm32"))]
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
        self.canvas_size = (camera_info.viewport_width, camera_info.viewport_height);
        for entry in &self.visuals {
            if let Ok(mut v) = entry.visual.lock() {
                if v.is_visible() {
                    v.prepare(device, queue, &entry.camera_info(camera_info));
                }
            }
        }
    }

    /// Prepare all visuals in the scene for rendering (WASM version)
    #[cfg(target_arch = "wasm32")]
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
        self.canvas_size = (camera_info.viewport_width, camera_info.viewport_height);
        for entry in &self.visuals {
            if let Ok(mut v) = entry.visual.try_borrow_mut() {
                if v.is_visible() {
                    v.prepare(device, queue, &entry.camera_info(camera_info));
                }
            }
        }
    }

    /// Render all visible visuals in the scene. The renderer is expected to
    /// have already bound the camera bind group at slot 0; every visual
    /// reads it via @group(0) and none of them overrides slot 0 themselves.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render(&self, render_pass: &mut wgpu::RenderPass) {
        let mut current = None;
        for entry in &self.visuals {
            if let Ok(v) = entry.visual.lock() {
                if v.is_visible() && self.enter_viewport(entry, &mut current, render_pass) {
                    v.render(render_pass);
                }
            }
        }
    }

    /// Render all visible visuals in the scene (WASM version)
    #[cfg(target_arch = "wasm32")]
    pub fn render(&self, render_pass: &mut wgpu::RenderPass) {
        use web_sys::console;
        use wasm_bindgen::JsValue;

        static mut RENDER_COUNT: u32 = 0;
        static mut LAST_VISUAL_COUNT: usize = 0;

        unsafe {
            RENDER_COUNT += 1;
            let visual_count = self.visuals.len();

            // Log when visual count changes OR on first few frames after change
            if visual_count != LAST_VISUAL_COUNT || (visual_count > 0 && RENDER_COUNT < LAST_VISUAL_COUNT as u32 + 5) {
                if visual_count != LAST_VISUAL_COUNT {
                    LAST_VISUAL_COUNT = visual_count;
                    console::log_1(&JsValue::from_str(&format!("[Scene::render] Visual count changed: {} visuals", visual_count)));
                }

                for (i, visual) in self.iter().enumerate() {
                    if let Ok(v) = visual.try_borrow() {
                        let msg = format!("  Visual {}: visible={}, name={}",
                            i, v.is_visible(), v.name());
                        console::log_1(&JsValue::from_str(&msg));
                    }
                }
            }
        }

        let mut current = None;
        for entry in &self.visuals {
            if let Ok(v) = entry.visual.try_borrow() {
                if v.is_visible() && self.enter_viewport(entry, &mut current, render_pass) {
                    v.render(render_pass);
                }
            }
        }
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visual::{Transform, Visual};
    use wgpu::RenderPass;

    struct DummyVisual {
        visible: bool,
        transform: Transform,
    }

    impl Visual for DummyVisual {
        fn prepare(&mut self, _device: &wgpu::Device, _queue: &wgpu::Queue, _camera_info: &crate::visual::CameraInfo) {}
        fn render(&self, _render_pass: &mut RenderPass) {}
        fn set_transform(&mut self, transform: Transform) {
            self.transform = transform;
        }
        fn transform(&self) -> &Transform {
            &self.transform
        }
        fn is_visible(&self) -> bool {
            self.visible
        }
        fn set_visible(&mut self, visible: bool) {
            self.visible = visible;
        }
    }

    #[test]
    fn viewports_have_to_be_inside_the_canvas() {
        let viewport = |x, width| Viewport { x, y: 0, width, height: 10 };
        assert!(viewport(50, 50).fits((100, 10)));
        assert!(!viewport(51, 50).fits((100, 10)));
        assert!(!viewport(0, 50).fits((100, 9)));
        assert!(!viewport(0, 0).fits((100, 10)));
        assert!(!viewport(u32::MAX, 2).fits((100, 10)));
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn test_scene_add_remove() {
        use std::sync::{Arc, Mutex};

        let mut scene = Scene::new();
        assert_eq!(scene.len(), 0);
        assert!(scene.is_empty());

        let visual = Arc::new(Mutex::new(DummyVisual {
            visible: true,
            transform: Transform::identity(),
        }));

        let idx = scene.add(visual.clone());
        assert_eq!(idx, 0);
        assert_eq!(scene.len(), 1);
        assert!(!scene.is_empty());

        let removed = scene.remove(idx);
        assert!(removed.is_some());
        assert_eq!(scene.len(), 0);
    }

    #[test]
    #[cfg(target_arch = "wasm32")]
    fn test_scene_add_remove() {
        use std::rc::Rc;
        use std::cell::RefCell;

        let mut scene = Scene::new();
        assert_eq!(scene.len(), 0);
        assert!(scene.is_empty());

        let visual = Rc::new(RefCell::new(DummyVisual {
            visible: true,
            transform: Transform::identity(),
        }));

        let idx = scene.add(visual.clone());
        assert_eq!(idx, 0);
        assert_eq!(scene.len(), 1);
        assert!(!scene.is_empty());

        let removed = scene.remove(idx);
        assert!(removed.is_some());
        assert_eq!(scene.len(), 0);
    }
}
