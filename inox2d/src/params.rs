use std::collections::{HashMap, HashSet};

use glam::{vec2, Vec2};

use crate::math::{
	deform::Deform,
	interp::{bi_interpolate_f32, bi_interpolate_vec2s_additive, cubic, InterpRange, InterpolateMode},
	matrix::Matrix2d,
};

/// Where `v` is between `range`'s ends, 0 to 1 (0 for a single point).
fn segment(range: InterpRange<f32>, v: f32) -> f32 {
	if range.end == range.beg {
		0.0
	} else {
		(v - range.beg) / (range.end - range.beg)
	}
}

/// Inochi2D's `interpolateCubic`: the value `t` of the way from point
/// (`x`, `y`) of an `xs` by `ys` grid, through the points around it
/// (repeating the edge ones).
fn cubic_point<T>(at: impl Fn(usize, usize) -> T, (xs, ys): (usize, usize), (x, y): (usize, usize), t: Vec2, is_vec2: bool) -> T
where
	T: Copy + std::ops::Mul<f32, Output = T> + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
{
	if xs < 2 {
		return at(0, 0);
	}
	let (x0, x3) = (x.saturating_sub(1), (x + 2).min(xs - 1));
	let row = |yp: usize| cubic(at(x0, yp), at(x, yp), at(x + 1, yp), at(x3, yp), t.x);
	if is_vec2 {
		let last = ys.saturating_sub(1) as isize;
		let yp = |k: isize| (y as isize + k - 1).clamp(0, last) as usize;
		cubic(row(yp(0)), row(yp(1)), row(yp(2)), row(yp(3)), t.y)
	} else {
		row(0)
	}
}
use crate::node::{
	components::{DeformSource, DeformStack, Drawable, Mesh, TransformStore, ZSort},
	InoxNodeUuid,
};
use crate::puppet::{InoxNodeTree, Partition, Puppet, World};

/// Parameter binding to a node. This allows to animate a node based on the value of the parameter that owns it.
pub struct Binding {
	pub node: InoxNodeUuid,
	pub is_set: Matrix2d<bool>,
	pub interpolate_mode: InterpolateMode,
	pub values: BindingValues,
}

#[derive(Debug, Clone)]
pub enum BindingValues {
	ZSort(Matrix2d<f32>),
	TransformTX(Matrix2d<f32>),
	TransformTY(Matrix2d<f32>),
	TransformTZ(Matrix2d<f32>),
	TransformSX(Matrix2d<f32>),
	TransformSY(Matrix2d<f32>),
	TransformRX(Matrix2d<f32>),
	TransformRY(Matrix2d<f32>),
	TransformRZ(Matrix2d<f32>),
	Deform(Matrix2d<Vec<Vec2>>),
	TintR(Matrix2d<f32>),
	TintG(Matrix2d<f32>),
	TintB(Matrix2d<f32>),
	ScreenTintR(Matrix2d<f32>),
	ScreenTintG(Matrix2d<f32>),
	ScreenTintB(Matrix2d<f32>),
	Opacity(Matrix2d<f32>),
}

#[derive(Debug, Clone)]
pub struct AxisPoints {
	pub x: Vec<f32>,
	pub y: Vec<f32>,
}

fn ranges_out(
	matrix: &Matrix2d<f32>,
	x_mindex: usize,
	x_maxdex: usize,
	y_mindex: usize,
	y_maxdex: usize,
) -> (InterpRange<f32>, InterpRange<f32>) {
	let out_top = InterpRange::new(matrix[(x_mindex, y_mindex)], matrix[(x_maxdex, y_mindex)]);
	let out_btm = InterpRange::new(matrix[(x_mindex, y_maxdex)], matrix[(x_maxdex, y_maxdex)]);
	(out_top, out_btm)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamUuid(pub u32);

/// Parameter. A simple bounded value that is used to animate nodes through bindings.
pub struct Param {
	pub uuid: ParamUuid,
	pub name: String,
	pub is_vec2: bool,
	pub min: Vec2,
	pub max: Vec2,
	pub defaults: Vec2,
	pub axis_points: AxisPoints,
	pub bindings: Vec<Binding>,
}

impl Param {
	/// Iterate all bindings
	pub(crate) fn iter_bindings(&self) -> impl Iterator<Item = &Binding> {
		self.bindings.iter()
	}

	/// Internal function that modifies puppet components according to one param set.
	/// Must be only called ONCE per frame to ensure correct behavior.
	///
	/// End users may repeatedly apply a same parameter for multiple times in between frames,
	/// but other facilities should be present to make sure this `apply()` is only called once per parameter.
	pub(crate) fn apply(&self, val: Vec2, nodes: &InoxNodeTree, comps: &mut Partition<'_>) {
		let val = val.clamp(self.min, self.max);
		let val_normed = (val - self.min) / (self.max - self.min);

		// calculate axis point indexes
		let (x_mindex, x_maxdex) = {
			let x_temp = self.axis_points.x.binary_search_by(|a| a.total_cmp(&val_normed.x));

			let last_idx = self.axis_points.x.len() - 1;

			match x_temp {
				Ok(_) | Err(_) if last_idx == 0 => (last_idx, last_idx),
				Ok(ind) if ind >= last_idx => (last_idx - 1, last_idx),
				Ok(ind) => (ind, ind + 1),
				Err(ind) => (ind - 1, ind),
			}
		};

		let (y_mindex, y_maxdex) = {
			let y_temp = self.axis_points.y.binary_search_by(|a| a.total_cmp(&val_normed.y));

			let last_idx = self.axis_points.y.len() - 1;

			match y_temp {
				Ok(_) | Err(_) if last_idx == 0 => (last_idx, last_idx),
				Ok(ind) if ind >= last_idx => (last_idx - 1, last_idx),
				Ok(ind) => (ind, ind + 1),
				Err(ind) => (ind - 1, ind),
			}
		};

		// Apply offset on each binding
		for binding in &self.bindings {
			if !comps.contains(binding.node) {
				continue;
			}

			let range_in = InterpRange::new(
				vec2(self.axis_points.x[x_mindex], self.axis_points.y[y_mindex]),
				vec2(self.axis_points.x[x_maxdex], self.axis_points.y[y_maxdex]),
			);

			let val_normed = val_normed.clamp(range_in.beg, range_in.end);

			let grid = (self.axis_points.x.len(), self.axis_points.y.len());
			let offset = vec2(
				segment(range_in.to_x(), val_normed.x),
				segment(range_in.to_y(), val_normed.y),
			);
			let cubic_mode = binding.interpolate_mode == InterpolateMode::Cubic;
			let value = |matrix: &Matrix2d<f32>| -> f32 {
				if cubic_mode {
					cubic_point(|x, y| matrix[(x, y)], grid, (x_mindex, y_mindex), offset, self.is_vec2)
				} else {
					let (out_top, out_bottom) = ranges_out(matrix, x_mindex, x_maxdex, y_mindex, y_maxdex);
					bi_interpolate_f32(val_normed, range_in, out_top, out_bottom, binding.interpolate_mode)
				}
			};

			match binding.values {
				BindingValues::ZSort(ref matrix) => {
					comps.get_mut::<ZSort>(binding.node).unwrap().0 +=
						value(matrix);
				}
				BindingValues::TransformTX(ref matrix) => {
					comps
						.get_mut::<TransformStore>(binding.node)
						.unwrap()
						.relative
						.translation
						.x += value(matrix);
				}
				BindingValues::TransformTY(ref matrix) => {
					comps
						.get_mut::<TransformStore>(binding.node)
						.unwrap()
						.relative
						.translation
						.y += value(matrix);
				}
				BindingValues::TransformTZ(ref matrix) => {
					comps
						.get_mut::<TransformStore>(binding.node)
						.unwrap()
						.relative
						.translation
						.z += value(matrix);
				}
				BindingValues::TransformSX(ref matrix) => {
					comps.get_mut::<TransformStore>(binding.node).unwrap().relative.scale.x *=
						value(matrix);
				}
				BindingValues::TransformSY(ref matrix) => {
					comps.get_mut::<TransformStore>(binding.node).unwrap().relative.scale.y *=
						value(matrix);
				}
				BindingValues::TransformRX(ref matrix) => {
					comps
						.get_mut::<TransformStore>(binding.node)
						.unwrap()
						.relative
						.rotation
						.x += value(matrix);
				}
				BindingValues::TransformRY(ref matrix) => {
					comps
						.get_mut::<TransformStore>(binding.node)
						.unwrap()
						.relative
						.rotation
						.y += value(matrix);
				}
				BindingValues::TransformRZ(ref matrix) => {
					comps
						.get_mut::<TransformStore>(binding.node)
						.unwrap()
						.relative
						.rotation
						.z += value(matrix);
				}
				BindingValues::Deform(ref matrix) => {
					let out_top = InterpRange::new(
						matrix[(x_mindex, y_mindex)].as_slice(),
						matrix[(x_maxdex, y_mindex)].as_slice(),
					);
					let out_bottom = InterpRange::new(
						matrix[(x_mindex, y_maxdex)].as_slice(),
						matrix[(x_maxdex, y_maxdex)].as_slice(),
					);

					// deform specified by a parameter must be direct, i.e., in the form of displacements of all vertices
					let direct_deform = {
						let Some(mesh) = comps.get::<Mesh>(binding.node) else {
							let target_name = nodes.get_node(binding.node).map(|n| n.name.as_str());
							tracing::error!(
								"Deform param target must have an associated Mesh. (Param: {}, Binding Node: {} ({:?}))",
								self.name,
								target_name.unwrap_or("<NO NAME>"),
								binding.node.0
							);
							continue;
						};

						let vert_len = mesh.vertices.len();
						let mut direct_deform: Vec<Vec2> = Vec::with_capacity(vert_len);
						direct_deform.resize(vert_len, Vec2::ZERO);

						if cubic_mode {
							for (i, deform) in direct_deform.iter_mut().enumerate() {
								// A file's deform shorter than the mesh moves the
								// rest of its vertices nothing, as the linear path.
								*deform = cubic_point(
									|x, y| matrix[(x, y)].get(i).copied().unwrap_or(Vec2::ZERO),
									grid,
									(x_mindex, y_mindex),
									offset,
									self.is_vec2,
								);
							}
						} else {
							bi_interpolate_vec2s_additive(
								val_normed,
								range_in,
								out_top,
								out_bottom,
								binding.interpolate_mode,
								&mut direct_deform,
							);
						}

						direct_deform
					};

					comps
						.get_mut::<DeformStack>(binding.node)
						.expect("Nodes being deformed must have a DeformStack component.")
						.push(DeformSource::Param(self.uuid), Deform::Direct(direct_deform));
				}
				// A file's binding of these on a node that draws nothing
				// changes nothing.
				BindingValues::TintR(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.tint.x *= value(matrix);
					}
				}
				BindingValues::TintG(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.tint.y *= value(matrix);
					}
				}
				BindingValues::TintB(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.tint.z *= value(matrix);
					}
				}
				BindingValues::ScreenTintR(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.screen_tint.x += value(matrix);
					}
				}
				BindingValues::ScreenTintG(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.screen_tint.y += value(matrix);
					}
				}
				BindingValues::ScreenTintB(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.screen_tint.z += value(matrix);
					}
				}
				BindingValues::Opacity(ref matrix) => {
					if let Some(drawable) = comps.get_mut::<Drawable>(binding.node) {
						drawable.blending.opacity *= value(matrix);
					}
				}
			}
		}
	}
}

/// Additional struct attached to a puppet for animating through params.
pub struct ParamCtx {
	values: HashMap<String, Vec2>,
}

impl ParamCtx {
	pub(crate) fn new(puppet: &Puppet) -> Self {
		Self {
			values: puppet.params.iter().map(|p| (p.0.to_owned(), p.1.defaults)).collect(),
		}
	}

	/// Reset all params to default value.
	pub(crate) fn reset(&mut self, params: &HashMap<String, Param>) {
		for (name, value) in self.values.iter_mut() {
			*value = params.get(name).unwrap().defaults;
		}
	}

	/// Set param with name to value `val`.
	pub fn set(&mut self, param_name: &str, val: Vec2) -> Result<(), SetParamError> {
		if let Some(value) = self.values.get_mut(param_name) {
			*value = val;
			Ok(())
		} else {
			Err(SetParamError::NoParameterNamed(param_name.to_string()))
		}
	}

	pub fn get(&self, param_name: &str) -> Result<Vec2, SetParamError> {
		if let Some(value) = self.values.get(param_name) {
			Ok(*value)
		} else {
			Err(SetParamError::NoParameterNamed(param_name.to_string()))
		}
	}

	/// Modify components as specified by all params. Must be called ONCE per frame.
	pub(crate) fn apply(&self, params: &HashMap<String, Param>, nodes: &InoxNodeTree, comps: &mut World) {
		let mut bindings_bucket = HashSet::new();

		for (param_name, _val) in self.values.iter() {
			for node in params.get(param_name).unwrap().iter_bindings().map(|b| b.node) {
				bindings_bucket.insert(node);
			}
		}

		let accessed_nodes: Vec<_> = bindings_bucket.iter().copied().collect();
		// In one order every time: offsets add up and opacities multiply in
		// floating point, so another order gives other bits, and a HashMap's
		// order differs between puppets and processes.
		let mut values: Vec<_> = self.values.iter().collect();
		values.sort_by(|a, b| a.0.cmp(b.0));
		comps.with_node_partitions(accessed_nodes.as_slice(), |mut comps, _| {
			for (param_name, val) in &values {
				params.get(*param_name).unwrap().apply(**val, nodes, &mut comps);
			}
		})
	}
}

/// Possible errors setting a param.
#[derive(Debug, thiserror::Error)]
pub enum SetParamError {
	#[error("No parameter named {0}")]
	NoParameterNamed(String),
}
