pub mod pendulum;
pub(crate) mod runge_kutta;

use std::collections::HashMap;

use glam::Vec2;

use crate::node::components::{
	MovedAnchor, PhysicsModel, RigidPendulumCtx, SimplePhysics, SpringPendulumCtx, TransformStore,
};
use crate::params::ParamUuid;
use crate::puppet::{InoxNodeTree, Puppet, World};

/// Global physics parameters for the puppet.
pub struct PuppetPhysics {
	pub pixels_per_meter: f32,
	pub gravity: f32,
}

type SimplePhysicsProps<'a> = (&'a PuppetPhysics, &'a SimplePhysics);

/// Components implementing this will be able to yield a parameter value every frame based on
/// - time history of transforms of the associated node.
/// - Physics simulation.
pub trait SimplePhysicsCtx {
	/// Type of input to the simulation.
	type Anchor;

	/// Convert node transform to input.
	fn calc_anchor(&self, props: &SimplePhysicsProps, transform: &TransformStore) -> Self::Anchor;
	/// Run one step of simulation given input.
	fn tick(&mut self, props: &SimplePhysicsProps, anchor: &Self::Anchor, t: f32, dt: f32);
	/// Convert simulation result into a parameter value to set.
	fn calc_output(&self, props: &SimplePhysicsProps, transform: &TransformStore, anchor: Self::Anchor) -> Vec2;
	/// Put the system at rest for `anchor`.
	fn rest(&mut self, props: &SimplePhysicsProps, anchor: &Self::Anchor);
}

/// Auto implemented trait for all `impl SimplePhysicsCtx`.
trait SimplePhysicsCtxCommon {
	fn update(&mut self, props: &SimplePhysicsProps, transform: &TransformStore, t: f32, dt: f32) -> Vec2;
}

impl<T: SimplePhysicsCtx> SimplePhysicsCtxCommon for T {
	/// Run physics simulation for one frame given provided methods. Handle big `dt` problems.
	fn update(&mut self, props: &SimplePhysicsProps, transform: &TransformStore, t: f32, dt: f32) -> Vec2 {
		// Timestep is limited to 10 seconds.
		// If you're getting 0.1 FPS, you have bigger issues to deal with.
		let mut h = dt.min(10.);

		let anchor = self.calc_anchor(props, transform);

		// Minimum physics timestep: 0.01s. If not satisfied, break simulation
		// into steps. As Inochi2D's `updateDriver`, the remainder is a step of
		// its own even when it is 0: a pendulum still follows its anchor.
		let mut t = t;
		while h > 0.01 {
			self.tick(props, &anchor, t, 0.01);
			t += 0.01;
			h -= 0.01;
		}
		self.tick(props, &anchor, t, h);

		self.calc_output(props, transform, anchor)
	}
}

/// Additional struct attached to a puppet for executing all physics nodes.
pub(crate) struct PhysicsCtx {
	/// Time since first simulation step.
	t: f32,
	/// How many steps were taken (counting to 2).
	steps: u8,
	param_uuid_to_name: HashMap<ParamUuid, String>,
}

impl PhysicsCtx {
	/// MODIFIES puppet. In addition to initializing self, installs physics contexts in the World of components
	pub fn new(puppet: &mut Puppet) -> Self {
		for node in puppet.nodes.iter() {
			if let Some(simple_physics) = puppet.node_comps.get::<SimplePhysics>(node.uuid).cloned() {
				puppet.node_comps.add(node.uuid, MovedAnchor::default());
				match simple_physics.model_type {
					PhysicsModel::RigidPendulum => puppet.node_comps.add(node.uuid, RigidPendulumCtx::default()),
					PhysicsModel::SpringPendulum => puppet.node_comps.add(node.uuid, SpringPendulumCtx::default()),
				}
			}
		}

		Self {
			t: 0.,
			steps: 0,
			param_uuid_to_name: puppet.params.iter().map(|p| (p.1.uuid, p.0.to_owned())).collect(),
		}
	}

	pub fn step(
		&mut self,
		puppet_physics: &PuppetPhysics,
		nodes: &InoxNodeTree,
		comps: &mut World,
		dt: f32,
	) -> HashMap<String, Vec2> {
		let mut values_to_apply = HashMap::new();

		// A step of 0 still moves pendulums with their anchors and sets the
		// params, as Inochi2D's `updateDriver` does.
		if dt < 0. {
			panic!("Time travel has happened.");
		}

		for node in nodes.iter() {
			if let Some(simple_physics) = comps.get::<SimplePhysics>(node.uuid) {
				// before we use some Rust dark magic so that two components can be mutably borrowed at the same time,
				// need to clone to workaround comps ownership problem
				let simple_physics = simple_physics.clone();
				let props = &(puppet_physics, &simple_physics);
				// Where a MeshGroup moved the node last frame, if it did.
				let moved = comps.get_mut::<MovedAnchor>(node.uuid).and_then(|moved| moved.0.take());
				// The first frame's pose includes where MeshGroups moved the
				// node in it, which the second step is the first to see.
				let at_rest = self.steps == 0 || (self.steps == 1 && moved.is_some());
				let transform = &moved.unwrap_or_else(|| {
					comps
						.get::<TransformStore>(node.uuid)
						.expect("All nodes with SimplePhysics must have associated TransformStore.")
						.clone()
				});

				// Each system starts at rest for its anchor in the first frame's
				// pose, so nothing swings as the puppet appears. (Inochi2D 0.8.7
				// starts each bob below its parent's origin in the rest pose, a
				// transform it cached before reading the node's own, and some
				// swing as a puppet loads.)
				fn run(ctx: &mut impl SimplePhysicsCtx, props: &SimplePhysicsProps, transform: &TransformStore, at_rest: bool, t: f32, dt: f32) -> Vec2 {
					if at_rest {
						let anchor = ctx.calc_anchor(props, transform);
						ctx.rest(props, &anchor);
					}
					ctx.update(props, transform, t, dt)
				}
				let param_value = if let Some(rigid_pendulum_ctx) = comps.get_mut::<RigidPendulumCtx>(node.uuid) {
					Some(run(rigid_pendulum_ctx, props, transform, at_rest, self.t, dt))
				} else if let Some(spring_pendulum_ctx) = comps.get_mut::<SpringPendulumCtx>(node.uuid) {
					Some(run(spring_pendulum_ctx, props, transform, at_rest, self.t, dt))
				} else {
					None
				};

				if let Some(param_value) = param_value {
					values_to_apply
						.entry(
							self.param_uuid_to_name
								.get(&simple_physics.param)
								.expect("A SimplePhysics node must reference a valid param.")
								.to_owned(),
						)
						.and_modify(|_| panic!("Two SimplePhysics nodes reference a same param."))
						.or_insert(param_value);
				}
			}
		}

		self.t += dt;
		self.steps = self.steps.saturating_add(1).min(2);

		values_to_apply
	}
}
