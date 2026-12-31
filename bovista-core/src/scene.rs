//! Scene graph for managing and rendering collections of visual objects.
//!
//! The [`Scene`] is a container that manages multiple visual objects and coordinates
//! their preparation and rendering. It handles platform-specific threading models
//! (`Arc<Mutex>` on native, `Rc<RefCell>` on WASM).

use crate::transparency::{Part, Transparency};
use crate::visual::{CameraInfo, DepthUse, Visual};
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};

#[cfg(not(target_arch = "wasm32"))]
mod sharing {
    use super::*;
    use std::sync::{Arc, Mutex, Weak};

    /// Something that a scene shares with whoever added it.
    pub type Shared<T> = Arc<Mutex<T>>;
    pub(super) type WeakVisualRef = Weak<Mutex<dyn Visual>>;

    /// Make something that a scene can share: `scene.add(share(visual))`.
    pub fn share<T>(value: T) -> Shared<T> {
        Arc::new(Mutex::new(value))
    }

    /// Access to what's shared, unless a panic or, on WASM, a caller further up prevents it.
    pub fn borrow_mut<T: ?Sized>(shared: &Shared<T>) -> Result<impl DerefMut<Target = T> + '_, String> {
        shared.lock().map_err(|e| format!("Lock error: {e}"))
    }

    /// The same, only to read.
    pub fn borrow<T: ?Sized>(shared: &Shared<T>) -> Result<impl Deref<Target = T> + '_, String> {
        borrow_mut(shared)
    }
}

#[cfg(target_arch = "wasm32")]
mod sharing {
    use super::*;
    use std::cell::RefCell;
    use std::rc::{Rc, Weak};

    /// Something that a scene shares with whoever added it.
    pub type Shared<T> = Rc<RefCell<T>>;
    pub(super) type WeakVisualRef = Weak<RefCell<dyn Visual>>;

    /// Make something that a scene can share: `scene.add(share(visual))`.
    pub fn share<T>(value: T) -> Shared<T> {
        Rc::new(RefCell::new(value))
    }

    /// Access to what's shared, unless a panic or, on WASM, a caller further up prevents it.
    pub fn borrow_mut<T: ?Sized>(shared: &Shared<T>) -> Result<impl DerefMut<Target = T> + '_, String> {
        shared.try_borrow_mut().map_err(|e| format!("Borrow error: {e}"))
    }

    /// The same, only to read.
    pub fn borrow<T: ?Sized>(shared: &Shared<T>) -> Result<impl Deref<Target = T> + '_, String> {
        shared.try_borrow().map_err(|e| format!("Borrow error: {e}"))
    }
}

use sharing::WeakVisualRef;
pub use sharing::{borrow, borrow_mut, share, Shared};

/// A visual that a scene shares with whoever added it.
pub type VisualRef = Shared<dyn Visual>;

/// Tells visuals apart.
fn address<T: ?Sized>(visual: &Shared<T>) -> usize {
    Shared::<T>::as_ptr(visual).cast::<()>() as usize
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

    fn overlaps(&self, other: &Self) -> bool {
        let apart = |a: u32, length: u32, b: u32, other: u32| a.saturating_add(length) <= b || b.saturating_add(other) <= a;
        !apart(self.x, self.width, other.x, other.width) && !apart(self.y, self.height, other.y, other.height)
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
/// let points = Arc::new(Mutex::new(points));
/// scene.add(points.clone());
///
/// // Per frame: prepare (updates GPU buffers) then render.
/// scene.prepare(&device, &queue, &camera_info);
/// renderer.render(&scene, &view, &depth_view, clear_color);
///
/// scene.remove(&points);
/// ```
pub struct Scene {
    visuals: Vec<Entry>,
    /// Size of the canvas, as of the last `prepare`.
    canvas_size: (u32, u32),
    transparency: Transparency,
    /// The visuals that were shown by the last `prepare`, by address. A weak reference
    /// keeps the address from being used again.
    prepared: HashMap<usize, WeakVisualRef>,
}

impl Scene {
    pub fn new() -> Self {
        Self {
            visuals: Vec::new(),
            canvas_size: (0, 0),
            transparency: Transparency::default(),
            prepared: HashMap::new(),
        }
    }

    /// Draw a visual in all of the canvas, after those that are there.
    pub fn add(&mut self, visual: VisualRef) {
        self.visuals.push(Entry { visual, viewport: None });
    }

    /// Like [`add`](Self::add), but draw the visual in part of the canvas only.
    ///
    /// The scene has one camera, whose image fills each viewport, so viewports
    /// should have its aspect ratio. A visual can be in several viewports of
    /// the same size. It isn't drawn where the viewport is empty or reaches
    /// outside of the canvas.
    pub fn add_in_viewport(&mut self, visual: VisualRef, viewport: Viewport) {
        self.visuals.push(Entry { visual, viewport: Some(viewport) });
    }

    /// What becomes of see-through surfaces that are behind each other. Set it
    /// before `prepare`.
    pub fn set_transparency(&mut self, transparency: Transparency) {
        self.transparency = match transparency {
            Transparency::Peeled { layers, inner_surfaces } => {
                Transparency::Peeled { layers: layers.clamp(1, Transparency::MAX_LAYERS), inner_surfaces }
            }
            other => other,
        };
    }

    pub(crate) fn transparency(&self) -> Transparency {
        self.transparency
    }

    fn whole_canvas(&self) -> Viewport {
        let (width, height) = self.canvas_size;
        Viewport { x: 0, y: 0, width, height }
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
            entry.viewport.unwrap_or(self.whole_canvas()).apply(render_pass);
            *current = entry.viewport;
        }
        true
    }

    /// Remove a visual, from all of its viewports, and return whether it was there. It keeps
    /// the tiles it has, and can be added again.
    pub fn remove<T: ?Sized>(&mut self, visual: &Shared<T>) -> bool {
        let count = self.visuals.len();
        self.visuals.retain(|entry| address(&entry.visual) != address(visual));
        self.visuals.len() < count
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

    /// Prepare all visuals in the scene for rendering
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
        self.canvas_size = (camera_info.viewport_width, camera_info.viewport_height);
        let mut prepared = HashMap::new();
        for entry in &self.visuals {
            let is_shown = borrow_mut(&entry.visual).map(|mut visual| {
                if visual.is_visible() {
                    visual.prepare(device, queue, &entry.camera_info(camera_info));
                    if visual.depth_use().is_see_through() && !visual.is_drawn_once(self.transparency) {
                        for &part in self.transparency.parts() { visual.prepare_part(device, part); }
                    }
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
        let mut waves = plan_waves(visible);
        if self.transparency != Transparency::InOrder {
            for wave in &mut waves { self.take_drawn_once(wave); }
        }
        waves
    }

    /// Move the visuals that are drawn only once to `drawn_once`.
    fn take_drawn_once(&self, wave: &mut Wave) {
        let (once, others): (Vec<usize>, Vec<usize>) = wave.see_through.iter().partition(|&&i| {
            borrow(&self.visuals[i].visual).is_ok_and(|visual| visual.is_drawn_once(self.transparency))
        });
        wave.see_through = others;
        wave.solids.retain(|i| !once.contains(i));
        wave.drawn_once = group_apart(once.into_iter().map(|i| (i, self.visuals[i].viewport)));
    }

    /// Draw some of the visuals, by index, or a part of those that are see-through. The
    /// renderer is expected to have already bound the camera bind group at slot 0, and the
    /// depth range at slot 3. No visual overrides those itself. It leaves the viewport as it was.
    pub(crate) fn draw(&self, indices: &[usize], part: Option<Part>, render_pass: &mut wgpu::RenderPass) {
        let mut current = None;
        for entry in indices.iter().map(|&i| &self.visuals[i]) {
            if self.enter_viewport(entry, &mut current, render_pass) {
                let Ok(visual) = borrow(&entry.visual) else { continue };
                match part {
                    Some(part) if visual.depth_use().is_see_through() => visual.render_part(render_pass, part),
                    _ => visual.render(render_pass),
                }
            }
        }
        if current.is_some() {
            self.whole_canvas().apply(render_pass);
        }
    }
}

/// Visuals, by index, that are drawn one group after the other.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave {
    pub in_order: Vec<usize>,
    /// Those that write depth.
    pub solids: Vec<usize>,
    /// Those of `solids` that what's behind them may still show through.
    pub see_through: Vec<usize>,
    /// Other see-through ones, to sort by a picture of each group: see [`Visual::is_drawn_once`].
    pub drawn_once: Vec<Vec<usize>>,
    /// Those that read depth.
    pub readers: Vec<usize>,
    /// Whether any of them can be hidden by what's drawn before.
    pub uses_depth: bool,
}

impl Wave {
    pub fn is_see_through(&self) -> bool {
        !(self.see_through.is_empty() && self.drawn_once.is_empty())
    }

    /// How many layers to peel, if that's at most `limit`. A picture only has one surface at
    /// each pixel.
    pub fn count_layers(&self, limit: u32) -> usize {
        if self.see_through.is_empty() { self.drawn_once.len().min(limit as usize) } else { limit as usize }
    }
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
        let is_in_order = matches!(depth_use, DepthUse::InOrder { .. });
        if is_in_order && started {
            (wave, started) = (wave + 1, false);
        }
        started |= !is_in_order;
        match last.iter_mut().find(|(other, _)| *other == viewport) {
            Some((_, state)) => *state = (wave, started),
            None => last.push((viewport, (wave, started))),
        }

        if wave >= waves.len() {
            waves.resize_with(wave + 1, Wave::default);
        }
        let wave = &mut waves[wave];
        wave.uses_depth |= depth_use != DepthUse::InOrder { tests_depth: false };
        match depth_use {
            DepthUse::InOrder { .. } => wave.in_order.push(index),
            DepthUse::Writes { see_through } => {
                wave.solids.push(index);
                if see_through { wave.see_through.push(index); }
            }
            DepthUse::Reads => wave.readers.push(index),
        }
    }
    waves
}

/// Put visuals in as few groups as possible, in which none is in front of another.
fn group_apart(visuals: impl Iterator<Item = (usize, Option<Viewport>)>) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<(usize, Option<Viewport>)>> = Vec::new();
    for (index, viewport) in visuals {
        let is_free = |group: &&mut Vec<(usize, Option<Viewport>)>| {
            group.iter().all(|&(_, other)| match (viewport, other) {
                (Some(a), Some(b)) => !a.overlaps(&b),
                _ => false,
            })
        };
        match groups.iter_mut().find(is_free) {
            Some(group) => group.push((index, viewport)),
            None => groups.push(vec![(index, viewport)]),
        }
    }
    groups.into_iter().map(|group| group.into_iter().map(|(index, _)| index).collect()).collect()
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::visual::Base;
    use wgpu::RenderPass;

    struct DummyVisual(Base);

    impl Visual for DummyVisual {
        fn base(&self) -> &Base { &self.0 }
        fn base_mut(&mut self) -> &mut Base { &mut self.0 }
        fn prepare(&mut self, _: &wgpu::Device, _: &wgpu::Queue, _: &CameraInfo) {}
        fn render(&self, _: &mut RenderPass) {}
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

    const ORDERED: DepthUse = DepthUse::InOrder { tests_depth: false };
    const SOLID: DepthUse = DepthUse::Writes { see_through: false };
    const GLASS: DepthUse = DepthUse::Writes { see_through: true };
    const FOG: DepthUse = DepthUse::Reads;

    /// (in_order, solids, whether any is see-through, readers)
    type Summary = (Vec<usize>, Vec<usize>, bool, Vec<usize>);

    fn waves(visuals: &[(Option<Viewport>, DepthUse)]) -> Vec<Summary> {
        plan_waves(visuals.iter().enumerate().map(|(i, &(viewport, depth_use))| (i, viewport, depth_use)))
            .into_iter()
            .map(|w| (w.in_order, w.solids, !w.see_through.is_empty(), w.readers))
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
    fn waves_know_if_they_can_be_hidden() {
        let additive = DepthUse::InOrder { tests_depth: true };
        for (depth_use, expected) in [(ORDERED, false), (additive, true), (SOLID, true), (FOG, true)] {
            assert_eq!(plan_waves([(0, None, depth_use)].into_iter())[0].uses_depth, expected);
        }
    }

    #[test]
    fn no_more_layers_than_surfaces() {
        let pictures = Wave { drawn_once: vec![vec![0], vec![1, 2]], ..Wave::default() };
        assert_eq!([1, 8].map(|limit| pictures.count_layers(limit)), [1, 2]);
        let with_others = Wave { see_through: vec![3], ..pictures };
        assert_eq!(with_others.count_layers(8), 8);
    }

    #[test]
    fn pictures_are_shared_by_visuals_that_are_apart() {
        let part = |x| Some(Viewport { x, y: 0, width: 10, height: 10 });
        let groups = |viewports: &[Option<Viewport>]| group_apart(viewports.iter().copied().enumerate());
        assert_eq!(groups(&[part(0), part(10), part(20)]), [vec![0, 1, 2]]);
        assert_eq!(groups(&[part(0), part(9), part(0), part(10)]), [vec![0, 3], vec![1], vec![2]]);
        assert_eq!(groups(&[None, part(0), None]), [vec![0], vec![1], vec![2]]);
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
    fn test_scene_add_remove() {
        let mut scene = Scene::new();
        assert_eq!(scene.len(), 0);
        assert!(scene.is_empty());

        let [first, second] = [(); 2].map(|_| share(DummyVisual(Base::new("dummy"))));
        scene.add(first.clone());
        scene.add(second.clone());
        scene.add_in_viewport(first.clone(), Viewport { x: 0, y: 0, width: 1, height: 1 });
        assert_eq!(scene.len(), 3);
        assert!(!scene.is_empty());

        assert!(scene.remove(&first)); // from both
        assert!(!scene.remove(&first));
        assert_eq!(scene.len(), 1);
        assert!(scene.remove(&second));
        assert!(scene.is_empty());
    }
}
