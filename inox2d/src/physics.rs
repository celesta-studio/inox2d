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
	param_uuid_to_name: HashMap<ParamUuid, String>,
}

impl PhysicsCtx {
	/// MODIFIES puppet. In addition to initializing self, installs physics contexts in the World of components
	pub fn new(puppet: &mut Puppet) -> Self {
		// As Inochi2D's `reset`, each bob starts hanging its length below its
		// anchor in the rest pose.
		if let Some(transform_ctx) = puppet.transform_ctx.as_mut() {
			transform_ctx.reset(&puppet.nodes, &mut puppet.node_comps);
			transform_ctx.update(&puppet.nodes, &mut puppet.node_comps);
		}
		for node in puppet.nodes.iter() {
			if let Some(simple_physics) = puppet.node_comps.get::<SimplePhysics>(node.uuid).cloned() {
				// The anchor Inochi2D 0.8.7 resets a pendulum to is the
				// parent's origin: the node's transform is cached while it is
				// constructed, before its own transform is read, and nothing
				// invalidates it until the first update.
				let parent = match node.lock_to_root {
					true => puppet.nodes.root_node_id,
					false => puppet.nodes.get_parent(node.uuid).uuid,
				};
				let bob = puppet.node_comps.get::<TransformStore>(parent).map(|transform| {
					let anchor = match simple_physics.local_only {
						true => puppet
							.node_comps
							.get::<TransformStore>(node.uuid)
							.unwrap()
							.relative
							.translation
							.truncate(),
						false => (transform.absolute * glam::Vec4::new(0.0, 0.0, 0.0, 1.0)).truncate().truncate(),
					};
					anchor + Vec2::new(0.0, simple_physics.props.length)
				});
				let bob = bob.unwrap_or(Vec2::ZERO);
				puppet.node_comps.add(node.uuid, MovedAnchor::default());
				match simple_physics.model_type {
					PhysicsModel::RigidPendulum => {
						let mut ctx = RigidPendulumCtx::default();
						ctx.bob = bob;
						puppet.node_comps.add(node.uuid, ctx);
					}
					PhysicsModel::SpringPendulum => {
						let mut ctx = SpringPendulumCtx::default();
						ctx.state.vars.bob_pos = bob;
						puppet.node_comps.add(node.uuid, ctx);
					}
				}
			}
		}

		Self {
			t: 0.,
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
				let transform = &moved.unwrap_or_else(|| {
					comps
						.get::<TransformStore>(node.uuid)
						.expect("All nodes with SimplePhysics must have associated TransformStore.")
						.clone()
				});

				let param_value = if let Some(rigid_pendulum_ctx) = comps.get_mut::<RigidPendulumCtx>(node.uuid) {
					Some(rigid_pendulum_ctx.update(props, transform, self.t, dt))
				} else if let Some(spring_pendulum_ctx) = comps.get_mut::<SpringPendulumCtx>(node.uuid) {
					Some(spring_pendulum_ctx.update(props, transform, self.t, dt))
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

		values_to_apply
	}
}
