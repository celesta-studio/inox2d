//! MeshGroups, as Inochi2D 0.8.7 draws them (`core/nodes/meshgroup/package.d`):
//! a group's deformed mesh moves the nodes under it.
//!
//! - When it loads, each group with triangles maps every whole point of its
//!   bounds to the triangle holding it (`precalculate`), and picks the nodes
//!   it moves (`setupChild`): the Parts and groups under it, through Parts
//!   and through Composites that propagate, and, with `translate_children`,
//!   the other nodes there by their translation.
//! - Each frame, in tree order, a group takes each triangle's transform
//!   from its rest shape to its deformed shape (`update`), and moves the
//!   nodes it picked (`filterChildren`): a static group adds the move to a
//!   node's deformation, a dynamic group replaces the deformation and draws
//!   the node in the group's space.

use std::collections::HashMap;

use glam::{Mat3, Mat4, Vec2, Vec3, Vec4, Vec4Swizzles};

use crate::node::components::{
	Composite, DeformStack, Mesh, MeshGroup, MovedAnchor, SimplePhysics, TexturedMesh, TransformStore,
};
use crate::node::{InoxNode, InoxNodeUuid};
use crate::puppet::{InoxNodeTree, World};

use super::TexturedMeshRenderCtx;

/// When a group moves a node: before its own deformation is final (static
/// groups, and nodes moved by their translation), or after it (dynamic
/// groups' drawables).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Filter {
	Pre,
	Post,
}

/// A row-major 3x3 matrix, as Inochi2D writes them.
fn rows(m: [f32; 9]) -> Mat3 {
	Mat3::from_cols_array(&m).transpose()
}

/// `points`' bounds, rounded out to whole units: left, top, right, bottom.
fn bounds<'a>(points: impl Iterator<Item = &'a Vec2>) -> Vec4 {
	let mut b = Vec4::new(f32::MAX, f32::MAX, -f32::MAX, -f32::MAX);
	for p in points {
		b = Vec4::new(b.x.min(p.x), b.y.min(p.y), b.z.max(p.x), b.w.max(p.y));
	}
	Vec4::new(b.x.floor(), b.y.floor(), b.z.ceil(), b.w.ceil())
}

/// Whether `p` is in triangle `t`, edges included (`isPointInTriangle`).
fn in_triangle(p: Vec2, t: [Vec2; 3]) -> bool {
	let sign = |p1: Vec2, p2: Vec2, p3: Vec2| (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y);
	let d1 = sign(p, t[0], t[1]);
	let d2 = sign(p, t[1], t[2]);
	let d3 = sign(p, t[2], t[0]);
	let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
	let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
	!(has_neg && has_pos)
}

/// A triangle's vertices.
fn triangle(vertices: &[Vec2], indices: &[u32], i: usize) -> [Vec2; 3] {
	[0, 1, 2].map(|k| vertices[indices[3 * i + k] as usize])
}

struct Group {
	dynamic: bool,
	/// Left, top, right, bottom, in whole units of the group's mesh.
	bounds: Vec4,
	width: i32,
	/// Per whole point of the bounds, row by row: 1 + the triangle holding it,
	/// or 0.
	bit_mask: Vec<u16>,
	/// Per triangle: its rest shape to coordinates along its two edges.
	offset_matrices: Vec<Mat3>,
	/// Per triangle, this frame: its rest shape to its deformed shape.
	transform_matrices: Vec<Mat3>,
	/// The group's own deformation this frame.
	deform: Vec<Vec2>,
	/// The group's transform this frame, and its inverse.
	forward: Mat4,
	inverse: Mat4,
}

impl Group {
	/// `precalculate`.
	fn new(dynamic: bool, mesh: &Mesh) -> Self {
		let mut group = Group {
			dynamic,
			bounds: Vec4::ZERO,
			width: 0,
			bit_mask: Vec::new(),
			offset_matrices: Vec::new(),
			transform_matrices: Vec::new(),
			deform: vec![Vec2::ZERO; mesh.vertices.len()],
			forward: Mat4::IDENTITY,
			inverse: Mat4::IDENTITY,
		};
		if mesh.indices.is_empty() {
			return group;
		}
		let vertices = &mesh.vertices;
		let count = mesh.indices.len() / 3;
		if let Err(why) = Self::check(mesh) {
			tracing::warn!("A MeshGroup deforms nothing: {why}");
			return Group {
				deform: group.deform,
				..Group::new(dynamic, &Mesh {
					vertices: Vec::new(),
					uvs: Vec::new(),
					indices: Vec::new(),
					origin: Vec2::ZERO,
				})
			};
		}
		group.bounds = bounds(vertices.iter());
		for i in 0..count {
			let [p1, p2, p3] = triangle(vertices, &mesh.indices, i);
			let axis0_len = (p2 - p1).length();
			let axis0 = (p2 - p1) / axis0_len;
			let axis1_len = (p3 - p1).length();
			let axis1 = (p3 - p1) / axis1_len;
			let rotate = rows([axis0.x, axis0.y, 0.0, -axis0.y, axis0.x, 0.0, 0.0, 0.0, 1.0]);
			let raxis1 = rotate * Vec3::new(axis1.x, axis1.y, 1.0);
			let (cos, sin) = (raxis1.x, raxis1.y);
			let scale = rows([
				if axis0_len > 0.0 { 1.0 / axis0_len } else { 0.0 },
				0.0,
				0.0,
				0.0,
				if axis1_len > 0.0 { 1.0 / axis1_len } else { 0.0 },
				0.0,
				0.0,
				0.0,
				1.0,
			]);
			let shear = rows([1.0, -cos / sin, 0.0, 0.0, 1.0 / sin, 0.0, 0.0, 0.0, 1.0]);
			let translate = rows([1.0, 0.0, -p1.x, 0.0, 1.0, -p1.y, 0.0, 0.0, 1.0]);
			group.offset_matrices.push(scale * shear * rotate * translate);
		}
		group.transform_matrices = group.offset_matrices.clone();

		let b = group.bounds;
		group.width = (b.z.ceil() - b.x.floor() + 1.0) as i32;
		let height = (b.w.ceil() - b.y.floor() + 1.0) as i32;
		group.bit_mask = vec![0; (group.width * height) as usize];
		for i in 0..count {
			let t = triangle(vertices, &mesh.indices, i);
			let tb = bounds(t.iter());
			let bwidth = (tb.z.ceil() - tb.x.floor() + 1.0) as i32;
			let bheight = (tb.w.ceil() - tb.y.floor() + 1.0) as i32;
			let (top, left) = (tb.y.floor() as i32, tb.x.floor() as i32);
			for y in 0..bheight {
				for x in 0..bwidth {
					let p = Vec2::new((left + x) as f32, (top + y) as f32);
					if in_triangle(p, t) {
						let p = p - Vec2::new(b.x, b.y);
						let at = p.y as i64 * group.width as i64 + p.x as i64;
						if let Some(bit) = usize::try_from(at).ok().and_then(|at| group.bit_mask.get_mut(at)) {
							*bit = i as u16 + 1;
						}
					}
				}
			}
		}
		group
	}

	/// Why `mesh` (from a file) cannot be a group's: whole triangles of its
	/// vertices, finite, in bounds of at most `MAX_POINTS` whole points, and
	/// at most `u16::MAX` triangles, as Inochi2D's mask holds.
	fn check(mesh: &Mesh) -> Result<(), String> {
		const MAX_POINTS: f64 = (1u64 << 24) as f64;
		if !mesh.indices.len().is_multiple_of(3) {
			return Err(format!("{} indices are not whole triangles", mesh.indices.len()));
		}
		if mesh.indices.len() / 3 > u16::MAX as usize {
			return Err(format!("{} triangles", mesh.indices.len() / 3));
		}
		if let Some(index) = mesh.indices.iter().find(|i| **i as usize >= mesh.vertices.len()) {
			return Err(format!("index {index} is past its {} vertices", mesh.vertices.len()));
		}
		if !mesh.vertices.iter().all(|v| v.is_finite()) {
			return Err("its vertices are not finite".to_owned());
		}
		// Where f32 holds every whole number, so whole points stay apart.
		const MAX_COORDINATE: f32 = (1u32 << 24) as f32;
		if !mesh.vertices.iter().all(|v| v.x.abs() < MAX_COORDINATE && v.y.abs() < MAX_COORDINATE) {
			return Err("its vertices are too far out".to_owned());
		}
		let area = |b: Vec4| (f64::from(b.z) - f64::from(b.x) + 1.0) * (f64::from(b.w) - f64::from(b.y) + 1.0);
		let points = area(bounds(mesh.vertices.iter()));
		if points > MAX_POINTS {
			return Err(format!("its bounds hold {points} whole points"));
		}
		// Each triangle's bounds are tested point by point.
		let tested: f64 = (0..mesh.indices.len() / 3)
			.map(|i| area(bounds(triangle(&mesh.vertices, &mesh.indices, i).iter())))
			.sum();
		if tested > 4.0 * MAX_POINTS {
			return Err(format!("its triangles' bounds hold {tested} whole points"));
		}
		Ok(())
	}

	/// `update`: each triangle's transform for this frame's deformation, and
	/// the group's transform.
	fn update(&mut self, mesh: &Mesh, absolute: Mat4) {
		if mesh.indices.is_empty() {
			return;
		}
		let deformed: Vec<Vec2> = mesh.vertices.iter().zip(&self.deform).map(|(v, d)| *v + *d).collect();
		for (i, transform) in self.transform_matrices.iter_mut().enumerate() {
			let [p1, p2, p3] = triangle(&deformed, &mesh.indices, i);
			*transform = rows([
				p2.x - p1.x,
				p3.x - p1.x,
				p1.x,
				p2.y - p1.y,
				p3.y - p1.y,
				p1.y,
				0.0,
				0.0,
				1.0,
			]) * self.offset_matrices[i];
		}
		self.forward = absolute;
		self.inverse = absolute.inverse();
	}

	/// Where the group's deformation moves point `c` of its rest mesh.
	fn moved(&self, c: Vec2) -> Vec2 {
		let b = self.bounds;
		if b.x <= c.x && c.x < b.z && b.y <= c.y && c.y < b.w {
			let at = (c.y - b.y) as i64 * self.width as i64 + (c.x - b.x) as i64;
			let bit = usize::try_from(at)
				.ok()
				.and_then(|at| self.bit_mask.get(at))
				.copied()
				.unwrap_or(0);
			if bit > 0 {
				return (self.transform_matrices[bit as usize - 1] * c.extend(1.0)).truncate();
			}
		}
		c
	}

	/// `filterChildren`: moves `vertices` (with `deform` their deformation)
	/// of a node whose transform is `matrix`. For a dynamic group the new
	/// deformation is in the group's space, and the node is drawn with the
	/// group's transform.
	fn filter(&self, vertices: &[Vec2], deform: &mut [Vec2], matrix: Mat4) {
		let center = self.inverse * matrix;
		let inverse = center.inverse();
		for (vertex, deform) in vertices.iter().zip(deform.iter_mut()) {
			let at = if self.dynamic { *vertex + *deform } else { *vertex };
			let c = (center * Vec4::new(at.x, at.y, 0.0, 1.0)).xy();
			let moved = self.moved(c);
			if self.dynamic {
				*deform = moved - *vertex;
			} else {
				// The move in the node's space, without the translation.
				*deform += inverse.transform_vector3((moved - c).extend(0.0)).truncate();
			}
		}
	}
}

/// How a group moves one node.
struct Move {
	group: InoxNodeUuid,
	filter: Filter,
	/// The transform the node's is relative to.
	parent: Mat4,
	/// The node's parent's transform.
	parent_matrix: Mat4,
}

/// The MeshGroups of a puppet and the nodes they move.
#[derive(Default)]
pub(crate) struct MeshGroupCtx {
	groups: HashMap<InoxNodeUuid, Group>,
	filters: HashMap<InoxNodeUuid, (InoxNodeUuid, Filter)>,
}

impl MeshGroupCtx {
	pub(crate) fn new(nodes: &InoxNodeTree, comps: &World) -> Self {
		let mut ctx = Self::default();
		for node in nodes.pre_order_iter() {
			let (Some(group), Some(mesh)) = (comps.get::<MeshGroup>(node.uuid), comps.get::<Mesh>(node.uuid)) else {
				continue;
			};
			let built = Group::new(group.dynamic, mesh);
			let has_triangles = !built.offset_matrices.is_empty();
			ctx.groups.insert(node.uuid, built);
			if !has_triangles {
				continue;
			}
			for child in nodes.get_children(node.uuid) {
				ctx.set_group(nodes, comps, node.uuid, group, child.uuid);
			}
		}
		ctx
	}

	/// `setupChild`'s `setGroup`.
	fn set_group(&mut self, nodes: &InoxNodeTree, comps: &World, group_id: InoxNodeUuid, group: &MeshGroup, id: InoxNodeUuid) {
		let is_group = comps.get::<MeshGroup>(id).is_some();
		let is_drawable = comps.get::<TexturedMesh>(id).is_some() || is_group;
		let is_composite = comps.get::<Composite>(id).is_some_and(|c| c.propagate_mesh_group);
		if group.translate_children || is_drawable {
			let filter = if is_drawable && group.dynamic {
				Filter::Post
			} else {
				Filter::Pre
			};
			self.filters.insert(id, (group_id, filter));
		} else {
			self.filters.remove(&id);
		}
		if (is_drawable && !is_group) || is_composite {
			for child in nodes.get_children(id) {
				self.set_group(nodes, comps, group_id, group, child.uuid);
			}
		}
	}

	/// Whether there is any group.
	pub(crate) fn is_empty(&self) -> bool {
		self.groups.is_empty()
	}

	/// The nodes whose deformation groups change, or whose own deformation
	/// moves others: they need a `DeformStack`, so that their deformation
	/// starts from zero every frame.
	pub(crate) fn deformed(&self) -> impl Iterator<Item = InoxNodeUuid> + '_ {
		self.filters.keys().chain(self.groups.keys()).copied()
	}

	/// Moves the nodes groups pick, after deformations are combined into
	/// `deforms`: in tree order, so a group is updated before the nodes under it.
	pub(crate) fn apply(&mut self, nodes: &InoxNodeTree, comps: &mut World, deforms: &mut [Vec2]) {
		if self.groups.is_empty() {
			return;
		}
		// Dynamic groups' drawables are drawn with the group's transform, set
		// once every node's own transform is known.
		let mut drawn_in_group = Vec::new();
		for node in nodes.pre_order_iter().skip(1) {
			let id = node.uuid;
			let parent = Self::parent_absolute(nodes, comps, node);
			Self::set_absolute(comps, node, parent);

			if let Some(group) = self.groups.get_mut(&id) {
				match comps.get::<DeformStack>(id) {
					Some(stack) => stack.combine(nodes, comps, &mut group.deform),
					None => group.deform.fill(Vec2::ZERO),
				}
			}

			if let Some(&(group_id, filter)) = self.filters.get(&id) {
				let propagating = comps.get::<Composite>(id).is_some_and(|c| c.propagate_mesh_group);
				if !propagating {
					// Inochi2D moves a node by its parent's transform, even
					// one locked to the root.
					let parent_matrix = comps
						.get::<TransformStore>(nodes.get_parent(id).uuid)
						.unwrap()
						.absolute;
					let moves = Move {
						group: group_id,
						filter,
						parent,
						parent_matrix,
					};
					self.filter(comps, deforms, node, moves, &mut drawn_in_group);
				}
			}

			if let Some(group) = self.groups.get_mut(&id) {
				let absolute = comps.get::<TransformStore>(id).unwrap().absolute;
				group.update(comps.get::<Mesh>(id).unwrap(), absolute);
			}
		}
		for (id, matrix) in drawn_in_group {
			comps.get_mut::<TransformStore>(id).unwrap().absolute = matrix;
		}
	}

	fn filter(
		&mut self,
		comps: &mut World,
		deforms: &mut [Vec2],
		node: &InoxNode,
		moves: Move,
		drawn_in_group: &mut Vec<(InoxNodeUuid, Mat4)>,
	) {
		let Move {
			group: group_id,
			filter,
			parent,
			parent_matrix,
		} = moves;
		let id = node.uuid;
		if self.groups.contains_key(&id) {
			// A group under a static group: its own triangles move. Under a
			// dynamic group, its deformation changes after its triangles are
			// taken, which then changes nothing.
			if filter == Filter::Pre {
				let mut deform = std::mem::take(&mut self.groups.get_mut(&id).unwrap().deform);
				let matrix = comps.get::<TransformStore>(id).unwrap().absolute;
				let vertices = &comps.get::<Mesh>(id).unwrap().vertices;
				self.groups[&group_id].filter(vertices, &mut deform, matrix);
				self.groups.get_mut(&id).unwrap().deform = deform;
			}
		} else if let Some(render_ctx) = comps.get::<TexturedMeshRenderCtx>(id) {
			let range = render_ctx.vert_offset as usize..render_ctx.vert_offset as usize + render_ctx.vert_len;
			let matrix = comps.get::<TransformStore>(id).unwrap().absolute;
			let vertices = &comps.get::<Mesh>(id).unwrap().vertices;
			let group = &self.groups[&group_id];
			group.filter(vertices, &mut deforms[range], matrix);
			if filter == Filter::Post {
				drawn_in_group.push((id, group.forward));
			}
		} else if filter == Filter::Pre {
			// A node moved by its translation, as its parent's transform sees it.
			let local = node.trans_offset.translation.truncate();
			let anchor = |comps: &World| {
				let store = comps.get::<TransformStore>(id).unwrap();
				match comps.get::<SimplePhysics>(id).map(|physics| physics.local_only) {
					Some(true) => store.relative.translation.truncate(),
					_ => (store.absolute * Vec4::new(0.0, 0.0, 0.0, 1.0)).xy(),
				}
			};
			let before = anchor(comps);
			let store = comps.get_mut::<TransformStore>(id).unwrap();
			let mut offset = [store.relative.translation.truncate() - local];
			self.groups[&group_id].filter(&[local], &mut offset, parent_matrix);
			store.relative.translation.x = local.x + offset[0].x;
			store.relative.translation.y = local.y + offset[0].y;
			Self::set_absolute(comps, node, parent);
			// A physics node's next step anchors where the move put it.
			if anchor(comps) != before {
				let moved = comps.get::<TransformStore>(id).unwrap().clone();
				if let Some(slot) = comps.get_mut::<MovedAnchor>(id) {
					slot.0 = Some(moved);
				}
			}
		}
	}

	/// The transform `node`'s is relative to, as `TransformCtx::update` takes it.
	fn parent_absolute(nodes: &InoxNodeTree, comps: &World, node: &InoxNode) -> Mat4 {
		let base = if node.lock_to_root {
			nodes.root_node_id
		} else {
			nodes.get_parent(node.uuid).uuid
		};
		comps.get::<TransformStore>(base).unwrap().absolute
	}

	fn set_absolute(comps: &mut World, node: &InoxNode, parent: Mat4) {
		let store = comps.get_mut::<TransformStore>(node.uuid).unwrap();
		store.absolute = parent * store.relative.to_matrix();
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use glam::vec2;

	/// A 10x10 square of two triangles, from (0, 0).
	fn square() -> Mesh {
		Mesh {
			vertices: vec![vec2(0.0, 0.0), vec2(10.0, 0.0), vec2(10.0, 10.0), vec2(0.0, 10.0)],
			uvs: Vec::new(),
			indices: vec![0, 1, 2, 0, 2, 3],
			origin: Vec2::ZERO,
		}
	}

	fn near(a: Vec2, b: Vec2) -> bool {
		(a - b).length() < 1e-4
	}

	#[test]
	fn every_whole_point_inside_names_its_triangle() {
		let group = Group::new(false, &square());
		assert_eq!(group.bounds, Vec4::new(0.0, 0.0, 10.0, 10.0));
		assert_eq!(group.width, 11);
		// Below the diagonal is triangle 1 (0, 1, 2), above it triangle 2.
		assert_eq!(group.bit_mask[(2 * 11 + 8) as usize], 1);
		assert_eq!(group.bit_mask[(8 * 11 + 2) as usize], 2);
	}

	#[test]
	fn a_mesh_that_cannot_be_a_group_deforms_nothing() {
		let past = Mesh {
			indices: vec![0, 1, 9],
			..square()
		};
		let huge = Mesh {
			vertices: vec![vec2(0.0, 0.0), vec2(1e9, 0.0), vec2(0.0, 1e9)],
			indices: vec![0, 1, 2],
			..square()
		};
		// Small bounds, but 4000 triangles each over all of them.
		let repeated = Mesh {
			vertices: vec![vec2(0.0, 0.0), vec2(4000.0, 0.0), vec2(0.0, 4000.0)],
			indices: [0, 1, 2].repeat(4000),
			..square()
		};
		for mesh in [past, huge, repeated] {
			let mut group = Group::new(false, &mesh);
			assert!(group.offset_matrices.is_empty());
			assert_eq!(group.deform.len(), mesh.vertices.len());
			group.update(&mesh, Mat4::IDENTITY);
			assert!(near(group.moved(vec2(0.5, 0.5)), vec2(0.5, 0.5)));
		}
	}

	#[test]
	fn an_undeformed_group_moves_nothing() {
		let mut group = Group::new(false, &square());
		group.update(&square(), Mat4::IDENTITY);
		assert!(near(group.moved(vec2(3.5, 6.25)), vec2(3.5, 6.25)));
	}

	#[test]
	fn a_static_group_adds_its_move_to_the_deformation() {
		let mesh = square();
		let mut group = Group::new(false, &mesh);
		// Stretch the square to twice its width.
		group.deform = vec![vec2(0.0, 0.0), vec2(10.0, 0.0), vec2(10.0, 0.0), vec2(0.0, 0.0)];
		group.update(&mesh, Mat4::IDENTITY);
		let vertices = [vec2(4.0, 2.0), vec2(20.0, 20.0)];
		let mut deform = [vec2(1.0, 1.0), vec2(0.0, 0.0)];
		group.filter(&vertices, &mut deform, Mat4::IDENTITY);
		// Inside: moved by the stretch, added to what it had.
		assert!(near(deform[0], vec2(1.0 + 4.0, 1.0)), "{:?}", deform[0]);
		// Outside the group: unchanged.
		assert!(near(deform[1], vec2(0.0, 0.0)));
	}

	#[test]
	fn a_dynamic_group_moves_deformed_vertices_into_its_space() {
		let mesh = square();
		let mut group = Group::new(true, &mesh);
		group.deform = vec![vec2(0.0, 0.0), vec2(10.0, 0.0), vec2(10.0, 0.0), vec2(0.0, 0.0)];
		let at = Mat4::from_translation(glam::Vec3::new(100.0, 0.0, 0.0));
		group.update(&mesh, at);
		// A node at the group's place: its deformed vertex (3, 2) is moved
		// to (6, 2), and its deformation becomes relative to its rest vertex.
		let vertices = [vec2(2.0, 2.0)];
		let mut deform = [vec2(1.0, 0.0)];
		group.filter(&vertices, &mut deform, at);
		assert!(near(deform[0], vec2(4.0, 0.0)), "{:?}", deform[0]);
	}
}
