//! Camera system for 3D navigation and projection.
//!
//! Provides a perspective or orthographic camera with intuitive controls for visualizing 3D data:
//! - Orbit: rotate around a target point
//! - Zoom: move closer/farther from target, or change the height of an orthographic view
//! - Pan: move the camera and its target sideways
//! - Frustum culling: test visibility of objects

use glam::{Mat4, Vec3, Vec4};

/// Projection mode for the camera
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProjectionMode {
    /// Perspective projection with field of view
    Perspective,
    /// Orthographic projection with fixed size
    Orthographic,
}

/// A camera for 3D visualization with orbit controls.
///
/// The camera uses a target-based system where the camera orbits around a fixed
/// point in space (the target). This is ideal for inspecting 3D objects and volumes.
///
/// # Coordinate System
///
/// Bovista uses a right-handed coordinate system:
/// - +X: Right
/// - +Y: Up
/// - +Z: Forward (towards viewer)
///
/// # Example
///
/// ```rust
/// use bovista::Camera;
/// use glam::Vec3;
///
/// let mut camera = Camera::new(16.0 / 9.0);
/// camera.position = Vec3::new(0.0, 0.0, 10.0);
/// camera.target = Vec3::ZERO;
///
/// // Orbit around target
/// camera.orbit(0.1, 0.1);
///
/// // Zoom in/out
/// camera.zoom(-1.0);
/// ```
#[derive(Clone)]
pub struct Camera {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    /// Vertical field of view in radians, for perspective.
    pub fov_y: f32,
    /// Width over height of the canvas.
    pub aspect_ratio: f32,
    /// Distance from which on things are visible.
    pub near: f32,
    /// Distance up to which things are visible.
    pub far: f32,
    pub projection_mode: ProjectionMode,
    /// Height of what's in view, in world units, for an orthographic projection.
    pub ortho_height: f32,
    /// Flip the image left-right. Needed to show data whose axes form a
    /// left-handed frame on screen, which no rotation can reproduce.
    pub mirrored: bool,
}

impl Camera {
    pub fn new(aspect_ratio: f32) -> Self {
        Self {
            position: Vec3::new(0.0, 0.0, 5.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y: 45.0_f32.to_radians(),
            aspect_ratio,
            near: 0.1,
            far: 100.0,
            projection_mode: ProjectionMode::Perspective,
            ortho_height: 2.0,
            mirrored: false,
        }
    }

    /// Set everything at once. Pass either `ortho_height`, for an orthographic view,
    /// or `fov_y` in degrees, for perspective.
    #[allow(clippy::too_many_arguments)]
    pub fn set_view(
        &mut self,
        position: [f32; 3],
        target: [f32; 3],
        up: [f32; 3],
        near: f32,
        far: f32,
        ortho_height: Option<f32>,
        fov_y: Option<f32>,
        mirrored: bool,
        aspect_ratio: f32,
    ) -> Result<(), &'static str> {
        match (ortho_height, fov_y) {
            (Some(height), None) => {
                self.projection_mode = ProjectionMode::Orthographic;
                self.ortho_height = height;
            }
            (None, Some(degrees)) => {
                self.projection_mode = ProjectionMode::Perspective;
                self.fov_y = degrees.to_radians();
            }
            _ => return Err("Pass exactly one of ortho_height and fov_y"),
        }
        self.position = position.into();
        self.target = target.into();
        self.up = up.into();
        self.near = near;
        self.far = far;
        self.mirrored = mirrored;
        self.aspect_ratio = aspect_ratio;
        Ok(())
    }

    pub fn view_matrix(&self) -> Mat4 {
        let view = Mat4::look_at_rh(self.position, self.target, self.up);
        if self.mirrored {
            Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * view
        } else {
            view
        }
    }

    pub fn projection_matrix(&self) -> Mat4 {
        match self.projection_mode {
            ProjectionMode::Perspective => {
                Mat4::perspective_rh(self.fov_y, self.aspect_ratio, self.near, self.far)
            }
            ProjectionMode::Orthographic => {
                let half_height = self.ortho_height / 2.0;
                let half_width = half_height * self.aspect_ratio;
                Mat4::orthographic_rh(
                    -half_width,
                    half_width,
                    -half_height,
                    half_height,
                    self.near,
                    self.far,
                )
            }
        }
    }

    pub fn view_projection_matrix(&self) -> Mat4 {
        self.projection_matrix() * self.view_matrix()
    }

    pub fn update_aspect_ratio(&mut self, aspect_ratio: f32) {
        self.aspect_ratio = aspect_ratio;
    }

    /// Orbit the camera around the target, by angles in radians. +Y stays up.
    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        let radius = (self.position - self.target).length();

        // Convert to spherical coordinates
        let offset = self.position - self.target;
        let mut theta = offset.z.atan2(offset.x);
        let mut phi = (offset.y / radius).acos();

        // Apply rotation (X inverted for natural feel)
        theta += delta_x;
        phi = (phi - delta_y).clamp(0.1, std::f32::consts::PI - 0.1);

        // Convert back to cartesian
        let x = radius * phi.sin() * theta.cos();
        let y = radius * phi.cos();
        let z = radius * phi.sin() * theta.sin();

        self.position = self.target + Vec3::new(x, y, z);
    }

    /// Pan the camera (move both position and target in the view plane), by world units
    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        // Get camera's right and up vectors
        let forward = (self.target - self.position).normalize();
        let right = forward.cross(self.up).normalize();
        let up = right.cross(forward).normalize();
        let right = if self.mirrored { -right } else { right };

        // Move both position and target
        let offset = right * delta_x + up * delta_y;
        self.position += offset;
        self.target += offset;
    }

    /// Zoom by moving camera closer/farther from target (perspective)
    /// or adjusting ortho height (orthographic)
    /// Uses exponential scaling for smooth, consistent zoom at all distances: 0.1% per unit
    /// of `delta`. Positive zooms out.
    pub fn zoom(&mut self, delta: f32) {
        let scale = 1.001_f32.powf(delta);
        match self.projection_mode {
            ProjectionMode::Perspective => {
                self.position = self.target + (self.position - self.target) * scale.max(1e-4);
            }
            ProjectionMode::Orthographic => self.set_ortho_height(self.ortho_height * scale),
        }
    }

    /// Set the projection mode
    pub fn set_projection_mode(&mut self, mode: ProjectionMode) {
        self.projection_mode = mode;
    }

    /// Get the current projection mode
    pub fn projection_mode(&self) -> ProjectionMode {
        self.projection_mode
    }

    /// Set the orthographic view height
    pub fn set_ortho_height(&mut self, height: f32) {
        self.ortho_height = height.max(0.001);
    }

    /// Get the orthographic view height
    pub fn ortho_height(&self) -> f32 {
        self.ortho_height
    }

    /// Face `center` head-on from `distance` away along `normal`, picking a
    /// stable up vector. Used to align the camera with an oblique slice
    /// plane (e.g. in orthographic mode) so the slice fills the view.
    pub fn look_along(&mut self, center: Vec3, normal: Vec3, distance: f32) {
        let forward = normal.normalize_or_zero();
        if forward == Vec3::ZERO {
            return;
        }
        self.position = center + forward * distance;
        self.target = center;
        // Use world-Z as the up reference when the normal is near-vertical,
        // world-Y otherwise, so `right` never degenerates.
        let reference = if forward.y.abs() > 0.9 { Vec3::Z } else { Vec3::Y };
        let right = forward.cross(reference).normalize_or_zero();
        self.up = right.cross(forward).normalize_or_zero();
    }
}

impl Default for Camera {
    fn default() -> Self {
        Self::new(1.0)
    }
}

/// The side planes of the camera's view frustum
///
/// Each plane is represented as Vec4(a, b, c, d) where the plane equation is:
/// ax + by + cz + d = 0
///
/// Points are inside the frustum if they're on the positive side of all planes.
#[derive(Clone, Debug, PartialEq)]
pub struct FrustumPlanes {
    /// Left plane (points to the right are inside)
    pub left: Vec4,
    /// Right plane (points to the left are inside)
    pub right: Vec4,
    /// Top plane (points below are inside)
    pub top: Vec4,
    /// Bottom plane (points above are inside)
    pub bottom: Vec4,
}

impl FrustumPlanes {
    /// Extract frustum planes from a view-projection matrix
    ///
    /// Uses the Gribb-Hartmann method: planes can be extracted directly from
    /// the rows of the VP matrix.
    pub fn from_view_projection_matrix(vp: &Mat4) -> Self {
        // Extract rows of the matrix
        let row0 = vp.row(0);
        let row1 = vp.row(1);
        let row3 = vp.row(3);

        // Extract and normalize planes
        let left = normalize_plane(row3 + row0);
        let right = normalize_plane(row3 - row0);
        let bottom = normalize_plane(row3 + row1);
        let top = normalize_plane(row3 - row1);

        Self {
            left,
            right,
            top,
            bottom,
        }
    }

    /// Test if an AABB is visible within the frustum, ignoring near/far planes
    ///
    /// This is useful for slice plane visualizations where you want to show
    /// chunks at any depth, and the slice plane intersection handles depth culling.
    /// Only tests against the side planes (left, right, top, bottom).
    pub fn contains_aabb_xy(&self, min: Vec3, max: Vec3) -> bool {
        // Only test against side planes, skip near/far
        for plane in [&self.left, &self.right, &self.top, &self.bottom] {
            let p_vertex = Vec3::new(
                if plane.x >= 0.0 { max.x } else { min.x },
                if plane.y >= 0.0 { max.y } else { min.y },
                if plane.z >= 0.0 { max.z } else { min.z },
            );

            if plane.x * p_vertex.x + plane.y * p_vertex.y + plane.z * p_vertex.z + plane.w < 0.0 {
                return false;
            }
        }

        true
    }
}

impl Camera {
    /// Get the frustum planes for this camera
    ///
    /// The frustum defines the visible region in world space. Objects outside
    /// the frustum can be culled (not rendered).
    pub fn frustum_planes(&self) -> FrustumPlanes {
        FrustumPlanes::from_view_projection_matrix(&self.view_projection_matrix())
    }
}

/// Normalize a plane equation to unit normal length
///
/// Plane equation: ax + by + cz + d = 0
/// After normalization, (a, b, c) has length 1
fn normalize_plane(plane: Vec4) -> Vec4 {
    let length = (plane.x * plane.x + plane.y * plane.y + plane.z * plane.z).sqrt();
    if length > 0.0 {
        plane / length
    } else {
        plane
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cameras() -> [Camera; 2] {
        let mut perspective = Camera::new(1.5);
        perspective.position = Vec3::new(3.0, 2.0, 6.0);
        perspective.target = Vec3::new(1.0, -1.0, 0.5);
        let mut orthographic = perspective.clone();
        orthographic.set_projection_mode(ProjectionMode::Orthographic);
        orthographic.set_ortho_height(4.0);
        [perspective, orthographic]
    }

    /// Where a point is on screen, from -1 to 1, with y up.
    fn on_screen(camera: &Camera, point: Vec3) -> Vec3 {
        camera.view_projection_matrix().project_point3(point)
    }

    fn assert_near(a: Vec3, b: Vec3) {
        assert!(a.abs_diff_eq(b, 1e-3), "{a} is not {b}");
    }

    #[test]
    fn the_target_stays_in_the_center() {
        for mut camera in cameras() {
            let changes: [fn(&mut Camera); 4] =
                [|c| c.orbit(0.7, -0.4), |c| c.zoom(500.0), |c| c.pan(2.0, -3.0), |c| c.mirrored = true];
            for change in changes {
                change(&mut camera);
                assert_near(on_screen(&camera, camera.target).with_z(0.0), Vec3::ZERO);
            }
        }
    }

    #[test]
    fn x_is_right_and_y_is_up_unless_mirrored() {
        for mode in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
            let mut camera = Camera::new(1.0);
            camera.set_projection_mode(mode);
            let point = on_screen(&camera, Vec3::new(0.5, 0.25, 0.0));
            assert!(point.x > 0.0 && point.y > 0.0);
            camera.mirrored = true;
            assert_near(on_screen(&camera, Vec3::new(0.5, 0.25, 0.0)), point * Vec3::new(-1.0, 1.0, 1.0));
        }
    }

    #[test]
    fn an_orthographic_view_is_as_high_as_it_says() {
        let mut camera = Camera::new(2.0);
        camera.set_projection_mode(ProjectionMode::Orthographic);
        camera.set_ortho_height(6.0);
        assert_near(on_screen(&camera, Vec3::new(6.0, 3.0, 0.0)).with_z(0.0), Vec3::new(1.0, 1.0, 0.0));
    }

    #[test]
    fn orbiting_keeps_the_distance_and_stops_at_the_poles() {
        let [mut camera, _] = cameras();
        let (target, distance) = (camera.target, camera.position.distance(camera.target));
        for delta_y in [100.0, -100.0, 0.3] {
            camera.orbit(1.0, delta_y);
            assert_eq!(camera.target, target);
            assert!((camera.position.distance(target) - distance).abs() < 1e-3);
            assert!(camera.view_matrix().is_finite());
        }
    }

    #[test]
    fn panning_moves_the_view_by_world_units() {
        let [_, mut camera] = cameras();
        for mirrored in [false, true] {
            camera.mirrored = mirrored;
            let before = on_screen(&camera, Vec3::ZERO);
            camera.pan(1.5, -1.0); // what's shown goes the other way: half of 4 high, and of 6 wide
            assert_near(on_screen(&camera, Vec3::ZERO), before + Vec3::new(-0.5, 0.5, 0.0));
        }
    }

    #[test]
    fn zooming_back_undoes_it() {
        let [perspective, orthographic] = cameras();
        let mut camera = perspective.clone();
        camera.zoom(300.0);
        assert!(camera.position.distance(camera.target) > perspective.position.distance(perspective.target));
        camera.zoom(-300.0);
        assert_near(camera.position, perspective.position);

        let mut camera = orthographic.clone();
        camera.zoom(300.0);
        assert!(camera.ortho_height > 4.0);
        assert_eq!(camera.position, orthographic.position);
        camera.zoom(-1e6);
        assert!(camera.ortho_height > 0.0);
    }

    #[test]
    fn slices_can_be_faced_from_any_side() {
        for normal in [Vec3::X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::new(1.0, 9.0, 0.5)] {
            let mut camera = Camera::new(1.0);
            camera.look_along(Vec3::ONE, normal, 3.0);
            assert_near(camera.position, Vec3::ONE + normal.normalize() * 3.0);
            assert!(camera.up.is_normalized() && camera.up.dot(normal).abs() < 1e-3);
        }
        let mut camera = Camera::new(1.0);
        camera.look_along(Vec3::ONE, Vec3::ZERO, 3.0); // no direction, so it stays
        assert_eq!(camera.target, Vec3::ZERO);
    }

    #[test]
    fn views_are_either_perspective_or_orthographic() {
        let mut camera = Camera::new(1.0);
        let mut set = |height, fov| camera.set_view([0.0, 0.0, 9.0], [0.0; 3], [0.0, 1.0, 0.0], 1.0, 20.0, height, fov, false, 1.0);
        assert!(set(None, None).is_err());
        assert!(set(Some(1.0), Some(45.0)).is_err());
        assert!(set(None, Some(90.0)).is_ok());
        assert_eq!(camera.projection_mode(), ProjectionMode::Perspective);
        // at 90 degrees, what's as high as it's far away is at the edge
        assert_near(on_screen(&camera, Vec3::new(9.0, -9.0, 0.0)).with_z(0.0), Vec3::new(1.0, -1.0, 0.0));
    }

    #[test]
    fn the_frustum_has_what_is_on_screen() {
        for camera in cameras() {
            let frustum = camera.frustum_planes();
            let has = |center: Vec3| frustum.contains_aabb_xy(center - 0.1, center + 0.1);
            assert!(has(camera.target));
            let forward = (camera.target - camera.position).normalize();
            let right = forward.cross(camera.up).normalize();
            for direction in [right, right.cross(forward)] {
                assert!(!has(camera.target + direction * 20.0));
                assert!(!has(camera.target - direction * 20.0));
            }
        }
    }
}
