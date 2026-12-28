//! Scene graph for managing and rendering collections of visual objects.
//!
//! The [`Scene`] is a container that manages multiple visual objects and coordinates
//! their preparation and rendering. It handles platform-specific threading models
//! (`Arc<Mutex>` on native, `Rc<RefCell>` on WASM).

use crate::visual::{CameraInfo, DepthUse, Visual};
use std::any::Any;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};

#[cfg(target_arch = "wasm32")]
use std::rc::Rc;
#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;

/// A visual that a scene shares with whoever added it.
#[cfg(not(target_arch = "wasm32"))]
pub type VisualRef = Arc<Mutex<dyn Visual>>;
#[cfg(not(target_arch = "wasm32"))]
type WeakVisualRef = std::sync::Weak<Mutex<dyn Visual>>;

/// A visual that a scene shares with whoever added it.
#[cfg(target_arch = "wasm32")]
pub type VisualRef = Rc<RefCell<dyn Visual>>;
#[cfg(target_arch = "wasm32")]
type WeakVisualRef = std::rc::Weak<RefCell<dyn Visual>>;

/// Access to a visual, unless a panic or, on WASM, a caller further up prevents it.
#[cfg(not(target_arch = "wasm32"))]
fn borrow_mut(visual: &VisualRef) -> Result<impl DerefMut<Target = dyn Visual> + '_, String> {
    visual.lock().map_err(|e| format!("Lock error: {e}"))
}
#[cfg(target_arch = "wasm32")]
fn borrow_mut(visual: &VisualRef) -> Result<impl DerefMut<Target = dyn Visual> + '_, String> {
    visual.try_borrow_mut().map_err(|e| format!("Borrow error: {e}"))
}

/// The same, only to read.
#[cfg(not(target_arch = "wasm32"))]
fn borrow(visual: &VisualRef) -> Result<impl Deref<Target = dyn Visual> + '_, String> {
    borrow_mut(visual)
}
#[cfg(target_arch = "wasm32")]
fn borrow(visual: &VisualRef) -> Result<impl Deref<Target = dyn Visual> + '_, String> {
    visual.try_borrow().map_err(|e| format!("Borrow error: {e}"))
}

/// Apply `f` to a visual, if it's a `T`.
pub fn with_visual_mut<T: Visual, F: FnOnce(&mut T) -> R, R>(visual: &VisualRef, f: F) -> Result<R, String> {
    let mut visual = borrow_mut(visual)?;
    let visual: &mut dyn Any = &mut *visual;
    visual.downcast_mut().map(f).ok_or_else(|| format!("Failed to downcast to {}", std::any::type_name::<T>()))
}

/// Apply `f` to a visual, if it's a `T`, without changing it.
pub fn with_visual_ref<T: Visual, F: FnOnce(&T) -> R, R>(visual: &VisualRef, f: F) -> Result<R, String> {
    let visual = borrow(visual)?;
    let visual: &dyn Any = &*visual;
    visual.downcast_ref().map(f).ok_or_else(|| format!("Failed to downcast to {}", std::any::type_name::<T>()))
}

/// Tells visuals apart.
fn address(visual: &VisualRef) -> usize {
    VisualRef::as_ptr(visual).cast::<()>() as usize
}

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
/// in insertion order and rendered in that same order, except that those that read
/// depth come after those that write it; see [`DepthUse`].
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
/// renderer.render(&scene, &view, &depth_view, clear_color);
///
/// // Remove a visual by its insertion index.
/// scene.remove(index);
/// ```
pub struct Scene {
    visuals: Vec<Entry>,
    /// Size of the canvas, as of the last `prepare`.
    canvas_size: (u32, u32),
    /// The visuals that were shown by the last `prepare`, by address. A weak reference
    /// keeps the address from being used again.
    prepared: HashMap<usize, WeakVisualRef>,
}

impl Scene {
    pub fn new() -> Self {
        Self {
            visuals: Vec::new(),
            canvas_size: (0, 0),
            prepared: HashMap::new(),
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
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
        self.canvas_size = (camera_info.viewport_width, camera_info.viewport_height);
        let mut prepared = HashMap::new();
        for entry in &self.visuals {
            let is_shown = borrow_mut(&entry.visual).map(|mut visual| {
                if visual.is_visible() {
                    visual.prepare(device, queue, &entry.camera_info(camera_info));
                }
                visual.is_visible()
            });
            // If it's in use elsewhere, there's no telling.
            if is_shown != Ok(false) {
                prepared.insert(address(&entry.visual), VisualRef::downgrade(&entry.visual));
            }
        }
        // Not when they're hidden or removed: scenes may be cleared and filled again for
        // every frame.
        for (address, visual) in std::mem::replace(&mut self.prepared, prepared) {
            if self.prepared.contains_key(&address) {
                continue;
            }
            if let Some(visual) = visual.upgrade() {
                if let Ok(mut visual) = borrow_mut(&visual) { visual.stop_loading(); }
            }
        }
    }

    /// The visible visuals, in the order to draw them in.
    pub(crate) fn plan(&self) -> Vec<Wave> {
        let visible = self.visuals.iter().enumerate().filter_map(|(i, entry)| {
            let visual = borrow(&entry.visual).ok()?;
            let depth_use = visual.is_visible().then(|| visual.depth_use())?;
            Some((i, entry.viewport, depth_use))
        });
        plan_waves(visible)
    }

    /// Draw some of the visuals, by index. The renderer is expected to have already bound
    /// the camera bind group at slot 0, and for visuals that read depth, the depth range
    /// at slot 3. No visual overrides those itself.
    pub(crate) fn draw(&self, indices: &[usize], render_pass: &mut wgpu::RenderPass) {
        let mut current = None;
        for entry in indices.iter().map(|&i| &self.visuals[i]) {
            if self.enter_viewport(entry, &mut current, render_pass) {
                if let Ok(visual) = borrow(&entry.visual) { visual.render(render_pass); }
            }
        }
    }
}

/// Visuals, by index, that are drawn one group after the other.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave {
    pub in_order: Vec<usize>,
    /// Those that write depth.
    pub solids: Vec<usize>,
    /// Whether anything behind `solids` can still show.
    pub see_through: bool,
    /// Those that read depth.
    pub readers: Vec<usize>,
}

/// Move visuals that read depth to after those that write it, as far as that's possible
/// without passing one that has to be drawn in order. Visuals in different viewports
/// don't affect each other.
fn plan_waves(visuals: impl Iterator<Item = (usize, Option<Viewport>, DepthUse)>) -> Vec<Wave> {
    let mut waves: Vec<Wave> = Vec::new();
    // By viewport: the last wave, and whether it has anything besides `in_order`.
    let mut last: Vec<(Option<Viewport>, (usize, bool))> = Vec::new();
    for (index, viewport, depth_use) in visuals {
        let (mut wave, mut started) = last
            .iter()
            .filter(|(other, _)| viewport.is_none() || other.is_none() || *other == viewport)
            .map(|(_, state)| *state)
            .max()
            .unwrap_or_default();
        if depth_use == DepthUse::InOrder && started {
            (wave, started) = (wave + 1, false);
        }
        started |= depth_use != DepthUse::InOrder;
        match last.iter_mut().find(|(other, _)| *other == viewport) {
            Some((_, state)) => *state = (wave, started),
            None => last.push((viewport, (wave, started))),
        }

        if wave >= waves.len() {
            waves.resize_with(wave + 1, Wave::default);
        }
        let wave = &mut waves[wave];
        match depth_use {
            DepthUse::InOrder => wave.in_order.push(index),
            DepthUse::Writes { see_through } => {
                wave.solids.push(index);
                wave.see_through |= see_through;
            }
            DepthUse::Reads => wave.readers.push(index),
        }
    }
    waves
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

    const ORDERED: DepthUse = DepthUse::InOrder;
    const SOLID: DepthUse = DepthUse::Writes { see_through: false };
    const GLASS: DepthUse = DepthUse::Writes { see_through: true };
    const FOG: DepthUse = DepthUse::Reads;

    /// (in_order, solids, see_through, readers) of each wave.
    fn waves(visuals: &[(Option<Viewport>, DepthUse)]) -> Vec<(Vec<usize>, Vec<usize>, bool, Vec<usize>)> {
        plan_waves(visuals.iter().enumerate().map(|(i, &(viewport, depth_use))| (i, viewport, depth_use)))
            .into_iter()
            .map(|w| (w.in_order, w.solids, w.see_through, w.readers))
            .collect()
    }

    #[test]
    fn readers_come_after_what_they_read() {
        assert_eq!(
            waves(&[(None, FOG), (None, SOLID), (None, FOG), (None, GLASS)]),
            [(vec![], vec![1, 3], true, vec![0, 2])]
        );
        assert_eq!(waves(&[(None, SOLID), (None, FOG)]), [(vec![], vec![0], false, vec![1])]);
        assert_eq!(waves(&[]), []);
    }

    #[test]
    fn nothing_passes_what_is_drawn_in_order() {
        assert_eq!(
            waves(&[(None, ORDERED), (None, FOG), (None, ORDERED), (None, ORDERED), (None, SOLID)]),
            [(vec![0], vec![], false, vec![1]), (vec![2, 3], vec![4], false, vec![])]
        );
    }

    #[test]
    fn viewports_are_planned_apart() {
        let part = |x| Some(Viewport { x, y: 0, width: 10, height: 10 });
        assert_eq!(
            waves(&[
                (part(0), FOG), (part(0), ORDERED), (part(10), FOG), (part(10), SOLID),
                (None, ORDERED), (part(10), SOLID),
            ]),
            [
                (vec![], vec![3], false, vec![0, 2]),
                // The whole canvas is above both.
                (vec![1, 4], vec![5], false, vec![]),
            ]
        );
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
