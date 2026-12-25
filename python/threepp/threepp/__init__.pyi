"""
threepp — a cross-platform C++ 3D library with the high-level API of three.js, exposed to Python (scene graph, geometries, materials, cameras, lights, OpenGL renderer + headless render-to-numpy).
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import os
import typing
from . import editor
from . import imgui
from . import plot
from . import ui
__all__: list[str] = ['AcousticMaterial', 'AcousticMaterials', 'AmbientLight', 'AnimationAction', 'AnimationBlendMode', 'AnimationClip', 'AnimationMixer', 'Approach', 'ArrayTaper', 'ArrowHelper', 'Articulation', 'ArticulationLink', 'Audio', 'AudioBuffer', 'AudioDistanceModel', 'AudioListener', 'AxesHelper', 'BVH', 'Background', 'BakePose', 'BarkStyle', 'BirdPlumage', 'BirdRole', 'BirdShape', 'BirdSpecies', 'BirdState', 'Blade', 'Blending', 'Blob', 'BokehPass', 'Bone', 'Box3', 'Box3Helper', 'BoxGeometry', 'BoxHelper', 'BranchingMode', 'BufferGeometry', 'Buggy', 'BuggyDrive', 'BuggyDust', 'BuggyDynamics', 'BuggyInput', 'BuggyPhysics', 'Bush', 'Camera', 'CameraHelper', 'Canvas', 'CapsuleGeometry', 'CatmullRomCurve3', 'CharacterController', 'CircleGeometry', 'Clock', 'Cloth', 'ClothMesh', 'Cluster', 'ColliderBox', 'Colonise', 'Color', 'ColorKeyframeTrack', 'ColorSpace', 'CombineOperation', 'Cone', 'ConeGeometry', 'ContactPoint', 'ContactSample', 'ContactSensor', 'ConvexGeometry', 'ConvexShape', 'Corridors', 'CrossQuad', 'CrownShape', 'Cruise', 'Curve2', 'Curve3', 'Cylinder', 'CylinderGeometry', 'DecalGeometry', 'DeformableAttachment', 'DepthPacking', 'DepthSensor', 'DirectionalLight', 'DirectionalLightHelper', 'DisplacedMesh', 'DistanceField', 'Downwash', 'DrivenBuggy', 'EXPONENTIAL', 'EXRLoader', 'EffectComposer', 'EglContext', 'Ellipsoid', 'ErosionType', 'Euler', 'Evade', 'ExtrudeGeometry', 'FactoryHall', 'FactoryHallArea', 'FactoryHallOpening', 'FactoryHallOpeningKind', 'FactoryHallParams', 'FactoryHallSide', 'Fence', 'FenceGate', 'FenceParams', 'FenceStyle', 'FenceTop', 'Filter', 'FixedTendon', 'Flare', 'Flock', 'FlockParams', 'Fog', 'FogExp2', 'Follower', 'Font', 'FontLoader', 'ForceTorqueSensor', 'FrameChannel', 'Frond', 'Furrowed', 'GLRenderer', 'GLTFLoader', 'GLTFResult', 'GTAOPass', 'Gait', 'GeoScene', 'GodRaysPass', 'GrassMesh', 'GridHelper', 'Group', 'GuardRail', 'GuardRailKind', 'GuardRailOpening', 'GuardRailParams', 'HAS_AUDIO', 'HAS_DLSS', 'HAS_EGL', 'HAS_FSR', 'HAS_IMGUI', 'HAS_PHYSX', 'HAS_PHYSX_GPU', 'HAS_USD', 'HAS_VULKAN', 'Hemisphere', 'HemisphereLight', 'HemisphereLightHelper', 'Hop', 'HorizontalAlignment', 'HumanoidAnimator', 'HumanoidGesture', 'HumanoidModel', 'HumanoidRig', 'INVERSE', 'IcosahedronGeometry', 'IcpOptions', 'IcpResult', 'IkController', 'IkControllerOptions', 'IkGoal', 'IkOptions', 'IkResult', 'IkSolver', 'IkStep', 'IkTask', 'ImagingSonar', 'ImagingSonarModel', 'ImguiContext', 'Imu', 'ImuModel', 'ImuSample', 'InstanceSway', 'InstancedMesh', 'Interpolation', 'Intersection', 'IsoMesh', 'Joint', 'JointEncoder', 'JointInfo', 'JointRange', 'JointSample', 'JointType', 'Junction', 'KeyframeTrack', 'LINEAR', 'LOD', 'Ladder', 'LadderKind', 'LadderParams', 'Lanceolate', 'Launch', 'Layers', 'Leader', 'Leaf', 'LeafShape', 'LeafStyle', 'LidarBeam', 'LidarModel', 'LidarParams', 'LidarReturn', 'Light', 'LightShadow', 'Line', 'LineBasicMaterial', 'LineCurve', 'LineCurve3', 'LineSegments', 'LoadKind', 'Lobed', 'LogLevel', 'LogRecord', 'Loner', 'Loop', 'Mapping', 'MarineRadar', 'MarineRadarModel', 'Massif', 'Material', 'Matrix3', 'Matrix4', 'Mesh', 'MeshBasicMaterial', 'MeshDepthMaterial', 'MeshLambertMaterial', 'MeshNormalMaterial', 'MeshPhongMaterial', 'MeshPhysicalMaterial', 'MeshStandardMaterial', 'ModelLoader', 'MountainBackdrop', 'MountainBackdropOptions', 'NONE', 'Needle', 'NoiseModel', 'NoiseType', 'NumberKeyframeTrack', 'OBJLoader', 'Object3D', 'Ocean', 'OctahedronGeometry', 'OrbitControls', 'OrthographicCamera', 'OutlinePass', 'OutputPass', 'Ovate', 'Ovoid', 'PALLET_HEIGHT', 'PALLET_LENGTH', 'PALLET_WIDTH', 'PMREMGenerator', 'PalletRack', 'PalletRackParams', 'PalletRackPlace', 'PalletRackRun', 'Papery', 'ParticleField', 'Pass', 'Passage', 'Path', 'PathTracedLidarSensor', 'Perched', 'PerspectiveCamera', 'PhysxGpuBatch', 'PhysxMaterial', 'PhysxSoftBodyMaterial', 'PhysxVehicle', 'PhysxWorld', 'PlanarReflection', 'PlaneGeometry', 'Plated', 'Plot', 'PlotCorner', 'PlotOverlay', 'PointHit', 'PointLight', 'PointLightHelper', 'Points', 'PointsMaterial', 'PolarGridHelper', 'PositionalAudio', 'PulseKind', 'Quad', 'Quaternion', 'QuaternionKeyframeTrack', 'RGBELoader', 'RadarMaterial', 'RadarMaterials', 'RadarPolarImage', 'RadarPolarization', 'RadarPpiDisplay', 'RadarPpiStyle', 'RainCell', 'RangeNoiseModel', 'Ray', 'RayHit', 'Raycaster', 'RectAreaLight', 'RenderPass', 'RigidBody', 'RingGeometry', 'River', 'RoadSign', 'RoadTunnel', 'Robot', 'Rock', 'RockLook', 'RockParams', 'RockShape', 'RoomEnvironment', 'RotationOrder', 'SENSOR_ONLY_LAYER', 'STLLoader', 'SVGLoader', 'SafetyFence', 'SafetyFenceInfill', 'SafetyFenceOpening', 'SafetyFenceOpeningKind', 'SafetyFenceParams', 'ScalarField', 'Scene', 'SceneWind', 'Sensor', 'Serrate', 'ShadowMaterial', 'Shape', 'ShapeGeometry', 'Side', 'Sign', 'Skeleton', 'SkeletonHelper', 'SkinnedMesh', 'SkinnedMeshBindMode', 'Sky', 'SoftBody', 'SoftMesh', 'SogLoader', 'SonarEchoKind', 'SonarFanDisplay', 'SonarFrame', 'SonarImage', 'SonarModel', 'SonarReflectivity', 'SonarSensor', 'SpatialAttachment', 'SpatialTendon', 'Sphere', 'SphereGeometry', 'SplatCloud', 'SplatData', 'SplatLoader', 'SplatPoseSet', 'SplineCurve', 'SpotLight', 'SpotLightHelper', 'Sprite', 'SpriteMaterial', 'StencilFunc', 'StencilOp', 'Stone', 'StreamCrossing', 'SurfaceMesh', 'SurfaceSet', 'TendonCable', 'TendonJoint', 'TerrainFalloff', 'TerrainGenerator', 'TerrainParams', 'Text2D', 'Text3D', 'TextBox', 'TextOverlay', 'TextPlace', 'TextSprite', 'Texture', 'TextureLoader', 'TextureWrapping', 'ToneMapping', 'TorusGeometry', 'TorusKnotGeometry', 'TransformBatch', 'TransformControls', 'TreeGenerator', 'TreeParams', 'TubeGeometry', 'Tunnel', 'URDFLoader', 'UnrealBloomPass', 'Vector2', 'Vector3', 'Vector4', 'VectorKeyframeTrack', 'VerticalAlignment', 'VesselWash', 'VoxelGrid', 'VulkanRenderer', 'WILD_PLANT_LEVELS', 'Walk', 'Warehouse', 'WarehouseDock', 'WarehouseLane', 'WarehouseLocation', 'WarehouseParams', 'WarehouseStaged', 'WarehouseTruck', 'WarehouseWay', 'WaterProperties', 'Weather', 'Whorl', 'WildPlant', 'Windscreen', 'WrenchSample', 'apply_terrain_preset', 'apply_tree_preset', 'bake_surface', 'capture_log', 'clamp', 'create_pallet', 'create_rock', 'damp', 'data_texture', 'deg_to_rad', 'douglas_wave_height', 'editor', 'egl_available', 'euclidean_modulo', 'float_texture', 'foliage_alpha_test', 'follow_slope', 'generate_uuid', 'icp_point_to_point', 'imgui', 'inverse_lerp', 'is_power_of_two', 'iso_mesh_to_geometry', 'lerp', 'make_bark_textures', 'make_flower_texture', 'make_foliage_texture', 'make_leaf_texture', 'make_load_geometry', 'make_load_material', 'make_needle_frond_texture', 'make_pallet_geometry', 'make_pallet_material', 'make_rock', 'make_sensor_mesh', 'make_tree', 'make_wild_plant', 'make_wild_plant_material', 'make_wild_plant_stand', 'map_linear', 'marching_cubes', 'merge_buffer_geometries', 'merge_vertices', 'nrl_sea_clutter_db', 'pallet_colliders', 'plot', 'rad_to_deg', 'rain_specific_attenuation', 'rain_volume_reflectivity', 'rand_float', 'rand_float_range', 'rand_float_spread', 'rand_int', 'rotate_equirect', 'sea_state_from_wave_height', 'select_lod', 'set_log_level', 'set_log_levels', 'simplify_geometry', 'sonar_ray_directions', 'splat_points_to_field', 'take_log', 'terrain_from_json', 'terrain_load_config', 'terrain_save_config', 'terrain_to_json', 'ui', 'voxel_downsample', 'vulkan_available', 'vulkan_no_contraction', 'vulkan_set_no_contraction', 'vulkan_validation_active', 'vulkan_validation_error_count', 'wild_plant_distances', 'write_wav']
class AcousticMaterial:
    """
    Backscatter per unit area: Lambert mu cos^2 plus a Kirchhoff facet glint.
    """
    @staticmethod
    def concrete() -> AcousticMaterial:
        ...
    @staticmethod
    def fish() -> AcousticMaterial:
        ...
    @staticmethod
    def gravel() -> AcousticMaterial:
        ...
    @staticmethod
    def mud() -> AcousticMaterial:
        ...
    @staticmethod
    def net() -> AcousticMaterial:
        ...
    @staticmethod
    def rock() -> AcousticMaterial:
        ...
    @staticmethod
    def sand() -> AcousticMaterial:
        ...
    @staticmethod
    def sea_surface() -> AcousticMaterial:
        ...
    @staticmethod
    def steel() -> AcousticMaterial:
        ...
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, lambert_db: typing.SupportsFloat | typing.SupportsIndex, reflection_loss_db: typing.SupportsFloat | typing.SupportsIndex = -10.0, rms_slope: typing.SupportsFloat | typing.SupportsIndex = 0.15000000596046448) -> None:
        ...
    def sigma0(self, cos_theta: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    @property
    def lambert_db(self) -> float:
        ...
    @lambert_db.setter
    def lambert_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def reflection_loss_db(self) -> float:
        ...
    @reflection_loss_db.setter
    def reflection_loss_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rms_slope(self) -> float:
        ...
    @rms_slope.setter
    def rms_slope(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class AcousticMaterials:
    """
    Acoustic material per stable instance id.
    """
    default_material: AcousticMaterial
    def __init__(self) -> None:
        ...
    def clear(self) -> None:
        ...
    def get(self, instance_id: typing.SupportsInt | typing.SupportsIndex) -> AcousticMaterial:
        ...
    def set(self, instance_id: typing.SupportsInt | typing.SupportsIndex, material: AcousticMaterial) -> None:
        ...
class AmbientLight(Light):
    def __init__(self, color: Color = ..., intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
class AnimationAction:
    blend_mode: AnimationBlendMode
    def cross_fade_to(self, other: AnimationAction, duration: typing.SupportsFloat | typing.SupportsIndex, warp: bool = False) -> AnimationAction:
        ...
    def fade_in(self, duration: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def fade_out(self, duration: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def get_effective_time_scale(self) -> float:
        ...
    def get_effective_weight(self) -> float:
        ...
    def halt(self, duration: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def is_running(self) -> bool:
        ...
    def is_scheduled(self) -> bool:
        ...
    def play(self) -> AnimationAction:
        ...
    def reset(self) -> AnimationAction:
        ...
    def set_duration(self, duration: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def set_effective_time_scale(self, time_scale: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def set_effective_weight(self, weight: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def set_loop(self, mode: Loop, repetitions: typing.SupportsInt | typing.SupportsIndex = -1) -> AnimationAction:
        ...
    def start_at(self, time: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    def stop(self) -> AnimationAction:
        ...
    def stop_fading(self) -> AnimationAction:
        ...
    def stop_warping(self) -> AnimationAction:
        ...
    def sync_with(self, action: AnimationAction) -> AnimationAction:
        ...
    def warp(self, start_time_scale: typing.SupportsFloat | typing.SupportsIndex, end_time_scale: typing.SupportsFloat | typing.SupportsIndex, duration: typing.SupportsFloat | typing.SupportsIndex) -> AnimationAction:
        ...
    @property
    def clamp_when_finished(self) -> bool:
        """
        A Loop.ONCE action (or one whose repetitions ran out) normally ends disabled, weight 0, which snaps the pose back. True pauses it on its last frame and keeps feeding that frame (three.js clampWhenFinished).
        """
    @clamp_when_finished.setter
    def clamp_when_finished(self, arg1: bool) -> None:
        ...
    @property
    def enabled(self) -> bool:
        """
        False zeroes the action's effective weight.
        """
    @enabled.setter
    def enabled(self, arg1: bool) -> None:
        ...
    @property
    def paused(self) -> bool:
        """
        True freezes the action's time (zero effective time scale).
        """
    @paused.setter
    def paused(self, arg1: bool) -> None:
        ...
    @property
    def time(self) -> float:
        """
        The action's local time in seconds, clamped or wrapped to the clip's duration by the loop mode.
        """
    @time.setter
    def time(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def time_scale(self) -> float:
        """
        Playback speed multiplier (1 = normal, 0 = frozen, negative = reverse).
        """
    @time_scale.setter
    def time_scale(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class AnimationBlendMode:
    """
    Members:
    
      NORMAL
    
      ADDITIVE
    """
    ADDITIVE: typing.ClassVar[AnimationBlendMode]  # value = <AnimationBlendMode.ADDITIVE: 1>
    NORMAL: typing.ClassVar[AnimationBlendMode]  # value = <AnimationBlendMode.NORMAL: 0>
    __members__: typing.ClassVar[dict[str, AnimationBlendMode]]  # value = {'NORMAL': <AnimationBlendMode.NORMAL: 0>, 'ADDITIVE': <AnimationBlendMode.ADDITIVE: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class AnimationClip:
    blend_mode: AnimationBlendMode
    @staticmethod
    def find_by_name(clips: collections.abc.Sequence[AnimationClip], name: str) -> AnimationClip:
        """
        The first clip named `name`, or None.
        """
    def __init__(self, name: str, duration: typing.SupportsFloat | typing.SupportsIndex = 1.0, tracks: collections.abc.Sequence[KeyframeTrack] = [], blend_mode: AnimationBlendMode = AnimationBlendMode.NORMAL) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def make_additive(self) -> None:
        """
        Convert every track to additive form and mark the clip Additive.
        """
    def reset_duration(self) -> None:
        """
        Recompute duration as the maximum track end time.
        """
    @property
    def duration(self) -> float:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def uuid(self) -> str:
        ...
class AnimationMixer:
    def __init__(self, root: typing.Any) -> None:
        ...
    def clip_action(self, clip: AnimationClip, blend_mode: AnimationBlendMode | None = None) -> AnimationAction:
        """
        Return (creating if needed) the AnimationAction for a clip on this mixer's root.
        """
    def stop_all_action(self) -> None:
        ...
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance all active actions by dt seconds and write the result into the scene graph.
        """
    @property
    def time(self) -> float:
        ...
    @time.setter
    def time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def time_scale(self) -> float:
        ...
    @time_scale.setter
    def time_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ArrayTaper:
    """
    Aperture taper of a line array: the sidelobe level / beamwidth trade.
    
    Members:
    
      Uniform
    
      Hann
    
      Hamming
    
      Taylor25
    """
    Hamming: typing.ClassVar[ArrayTaper]  # value = <ArrayTaper.Hamming: 2>
    Hann: typing.ClassVar[ArrayTaper]  # value = <ArrayTaper.Hann: 1>
    Taylor25: typing.ClassVar[ArrayTaper]  # value = <ArrayTaper.Taylor25: 3>
    Uniform: typing.ClassVar[ArrayTaper]  # value = <ArrayTaper.Uniform: 0>
    __members__: typing.ClassVar[dict[str, ArrayTaper]]  # value = {'Uniform': <ArrayTaper.Uniform: 0>, 'Hann': <ArrayTaper.Hann: 1>, 'Hamming': <ArrayTaper.Hamming: 2>, 'Taylor25': <ArrayTaper.Taylor25: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ArrowHelper(Object3D):
    def __init__(self, dir: Vector3 = ..., origin: Vector3 = ..., length: typing.SupportsFloat | typing.SupportsIndex = 1.0, color: Color = ..., head_length: typing.SupportsFloat | typing.SupportsIndex | None = None, head_width: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
    def set_color(self, color: Color) -> None:
        ...
    def set_direction(self, dir: Vector3) -> None:
        ...
    def set_length(self, length: typing.SupportsFloat | typing.SupportsIndex, head_length: typing.SupportsFloat | typing.SupportsIndex | None = None, head_width: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        ...
class Articulation:
    """
    A reduced-coordinate articulation (robot): a tree of links joined by revolute, prismatic or fixed joints. Build with add_link (root first), then finalize(); stepping the world drives the bound meshes.
    """
    def add_link(self, mesh: Mesh, parent: typing.Any = None, density: typing.SupportsFloat | typing.SupportsIndex = 1000.0, axis: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] = [0.0, 0.0, 1.0], anchor: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] = [0.0, 0.0, 0.0], lower: typing.Any = None, upper: typing.Any = None, stiffness: typing.SupportsFloat | typing.SupportsIndex = 0.0, damping: typing.SupportsFloat | typing.SupportsIndex = 0.0, max_force: typing.SupportsFloat | typing.SupportsIndex = 1000000.0, drive_target: typing.SupportsFloat | typing.SupportsIndex = 0.0, joint_type: str = 'revolute', joint_friction: typing.SupportsFloat | typing.SupportsIndex = 0.0, material: typing.Any = None) -> ArticulationLink:
        """
        Add a link. parent=None → the fixed/free root; otherwise attach an inbound joint at world-space `anchor` along world-space `axis`. joint_type='revolute' (hinge about axis), 'prismatic' (slider along axis) or 'fixed' (welded to the parent: a link of its own, with its own collider and mass, and no DOF, so it takes no place in joint_positions or set_drive_targets); any other name raises. lower/upper set the joint limits (radians for revolute, metres for prismatic; omit both for a free axis); stiffness/damping/max_force configure the PD drive (stiffness>0 motorizes it; leave 0 for a passive/force-controlled joint). Shape is inferred from the mesh (Box/Sphere/Capsule). `material` (from world.create_material) overrides the contact friction/restitution for this link's shape — e.g. a grippy, restitution-0 foot, or a per-env material for friction domain randomization; default uses the world's shared material. Returns an ArticulationLink.
        """
    def dof_order(self) -> numpy.typing.NDArray[numpy.int32]:
        """
        Per add-order joint, its low-level DOF slot in the direct-GPU joint buffers (PhysX cache order != add-order); raises RuntimeError before finalize(), when PhysX has not numbered the links yet. Use to map a GPU-trained policy back to the CPU getters: obs_gpu[dof_order[i]] = cpu[i]; cpu_target[i] = gpu_target[dof_order[i]].
        """
    def finalize(self) -> None:
        """
        Add the finished articulation to the scene. No links may be added afterwards.
        """
    def joint_positions(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        All revolute joint angles (radians) as one numpy array, in add_link order.
        """
    def joint_velocities(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        All revolute joint angular velocities (rad/s) as one numpy array.
        """
    def link(self, key: typing.Any) -> ArticulationLink:
        """
        The ArticulationLink at add-order index `key` (int, 0 = root, negatives count from the end) or registered under name `key` (str). For a URDF-loaded articulation every URDF link name resolves — a link attached by a FIXED joint maps to the link it was welded into, so a tool frame like a hand TCP still finds its body. Use it to add_force/add_impulse on one specific link (e.g. load the tool link with a catch impulse for two-way coupling) or to read its pose. The handle keeps the articulation, and so its world, alive.
        """
    def reset(self, position: Vector3, quaternion: Quaternion = ...) -> None:
        """
        Episode reset: teleport the root to `position` with optional `quaternion` orientation (default upright/identity), zero velocity, and zero all joint positions/velocities.
        """
    def root_state(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Root link world pose as numpy [px,py,pz, qx,qy,qz,qw] in one call.
        """
    def root_velocity(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Root link world-frame velocity as numpy [vx,vy,vz, wx,wy,wz] — the base linear + angular velocity a locomotion observation needs.
        """
    def set_drive_targets(self, targets: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
        """
        Set every joint's PD drive target from one numpy array — the batched hot path for vectorized stepping (one call instead of one per joint). One value per DOF; any other length raises ValueError.
        """
    def set_joint_positions(self, positions: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
        """
        Set all joint positions (in add_link order, as joint_positions reads them) and zero velocities — e.g. place a cart-pole hanging straight down for a swing-up demo. One value per DOF; any other length raises ValueError.
        """
    @property
    def drive_limits_are_forces(self) -> bool:
        """
        Whether every joint drive's max_force is enforced as a torque (True) or as a per-substep IMPULSE (False, PhysX's default: a 115 N·m cap on a 5 ms substep is really 23 kN·m). Read it into manifests; set it only before finalize().
        """
    @drive_limits_are_forces.setter
    def drive_limits_are_forces(self, arg1: bool) -> None:
        ...
    @property
    def link_names(self) -> list[str]:
        """
        All names link(name) resolves, in registration order. Populated by load_articulation with every URDF link name (root and fixed-collapsed children included); empty for a hand-built articulation.
        """
    @property
    def links(self) -> list[ArticulationLink]:
        """
        Every link as a list of ArticulationLink, in add_link order (root first). Each handle keeps the articulation, and so its world, alive.
        """
class ArticulationLink:
    """
    A link of an Articulation plus its inbound revolute joint (the root has none). Valid while its Articulation/world live.
    """
    def add_force(self, force: Vector3) -> None:
        """
        Apply an external force (N) to this link.
        """
    def add_force_at_pos(self, force: Vector3, world_pos: Vector3) -> None:
        """
        Apply an external force (N) at a WORLD point instead of at the centre of mass. add_force alone acts through the COM and so produces zero torque about this link's own joint — it cannot drive the articulation the way an offset load does. This adds the moment (world_pos - centre_of_mass) × force, which is what a cable over a pulley, a fingertip contact or a thruster on a boom actually applies. Note the arm is measured from the CENTRE OF MASS, not the link origin or the joint anchor.
        """
    def add_impulse(self, impulse: Vector3) -> None:
        """
        Apply an external impulse (kg·m/s) — e.g. a random shove. PhysX takes no impulse on an articulation link, so this goes in as the force that carries the same momentum through one substep (force = impulse / fixed_timestep), consumed by the next step().
        """
    def add_torque(self, torque: Vector3) -> None:
        """
        Apply an external torque (N·m) about this link's centre of mass.
        """
    def set_drive_target(self, target: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set the PD drive's target angle (radians).
        """
    def set_drive_velocity(self, velocity: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_max_joint_velocity(self, velocity: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Hard cap on this joint's speed, rad/s (m/s for prismatic), enforced by the solver; PhysX defaults to 100. Set it before the articulation is finalized.
        """
    def world_point(self, local_offset: Vector3) -> Vector3:
        """
        World position of a point given in this link's ACTOR frame — the same frame a spatial tendon attachment's relative_offset uses.
        """
    @property
    def is_root(self) -> bool:
        ...
    @property
    def joint_position(self) -> float:
        """
        Joint angle (radians).
        """
    @property
    def joint_velocity(self) -> float:
        """
        Joint angular velocity (rad/s).
        """
    @property
    def mass(self) -> float:
        """
        Mass (kg) PhysX computed for this link from its collider volume and the add_link density -- what a per-link gravity force on the direct-GPU path has to be scaled by, since write_link_force takes newtons at the centre of mass.
        """
    @property
    def position(self) -> Vector3:
        ...
    @property
    def quaternion(self) -> Quaternion:
        ...
class Audio:
    @typing.overload
    def __init__(self, listener: AudioListener, file: os.PathLike | str | bytes) -> None:
        ...
    @typing.overload
    def __init__(self, listener: AudioListener, buffer: AudioBuffer) -> None:
        ...
    def play(self) -> None:
        ...
    def play_one_shot(self, volume: typing.SupportsFloat | typing.SupportsIndex = 1.0, rate: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Play the sound once, from the start, over whatever of it already sounds. Volume and rate are factors on those of set_volume and set_playback_rate. Sixteen can sound at a time; one more takes the place of the oldest.
        """
    def seek_to_start(self) -> None:
        ...
    def set_looping(self, loop: bool) -> None:
        ...
    def set_playback_rate(self, rate: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Playback rate / pitch multiplier (1 = as recorded). Applies from the next audio period, a few ms, playing or not: ramp it to bend a loop's pitch, or re-roll it per trigger. A rate <= 0 is ignored.
        """
    def set_reverb_send(self, send: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        How much of this sound goes to the listener's reverb bus [0, 1] (AudioListener.set_reverb). A send: the dry signal keeps its own path.
        """
    def set_volume(self, volume: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def stop(self) -> None:
        ...
    def toggle_play(self) -> None:
        ...
    @property
    def is_playing(self) -> bool:
        ...
class AudioBuffer:
    """
    Sound held in memory, for any number of Audio and PositionalAudio to play.
    """
    def __init__(self, samples: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], sample_rate: typing.SupportsInt | typing.SupportsIndex = 44100) -> None:
        """
        Copies samples in [-1, 1]: (frames,) for one channel, (frames, channels) for more.
        """
    @property
    def channels(self) -> int:
        ...
    @property
    def duration(self) -> float:
        """
        In seconds.
        """
    @property
    def sample_rate(self) -> int:
        ...
class AudioDistanceModel:
    """
    Members:
    
      NONE
    
      INVERSE
    
      LINEAR
    
      EXPONENTIAL
    """
    EXPONENTIAL: typing.ClassVar[AudioDistanceModel]  # value = <AudioDistanceModel.EXPONENTIAL: 3>
    INVERSE: typing.ClassVar[AudioDistanceModel]  # value = <AudioDistanceModel.INVERSE: 1>
    LINEAR: typing.ClassVar[AudioDistanceModel]  # value = <AudioDistanceModel.LINEAR: 2>
    NONE: typing.ClassVar[AudioDistanceModel]  # value = <AudioDistanceModel.NONE: 0>
    __members__: typing.ClassVar[dict[str, AudioDistanceModel]]  # value = {'NONE': <AudioDistanceModel.NONE: 0>, 'INVERSE': <AudioDistanceModel.INVERSE: 1>, 'LINEAR': <AudioDistanceModel.LINEAR: 2>, 'EXPONENTIAL': <AudioDistanceModel.EXPONENTIAL: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class AudioListener(Object3D):
    def __init__(self) -> None:
        ...
    def set_reverb(self, rt60: typing.SupportsFloat | typing.SupportsIndex, wet: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Retune the shared reverb bus every sound sends to: rt60 is the decay time in seconds, wet the bus output gain [0, 1]. Each sound sets its own share with set_reverb_send.
        """
    @property
    def master_volume(self) -> float:
        ...
    @master_volume.setter
    def master_volume(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class AxesHelper(LineSegments):
    def __init__(self, size: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
class BVH:
    @staticmethod
    def distance(a: BVH, b: BVH, m1: Matrix4 = ..., m2: Matrix4 = ..., max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> float:
        """
        Smallest surface-to-surface distance: 0 when the meshes intersect, inf when either is empty or nothing is closer than max_distance. A finite max_distance seeds the pruning bound and is much cheaper than an exact search.
        """
    @staticmethod
    def distance_many(candidates: collections.abc.Sequence[BVH], targets: collections.abc.Sequence[BVH], max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> numpy.typing.NDArray[numpy.float32]:
        """
        (C, T) float32 array of surface-to-surface distances; 0 where they intersect, inf beyond max_distance.
        """
    @staticmethod
    def intersect(a: BVH, b: BVH, m1: Matrix4 = ..., m2: Matrix4 = ..., accurate: bool = True) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N, 3) float32 points of intersection, one per intersecting triangle pair. With accurate=True each point lies on both surfaces; accurate=False is the cheap conservative form that reports the centres of overlapping leaf boxes.
        """
    @staticmethod
    def intersect_many(candidates: collections.abc.Sequence[BVH], targets: collections.abc.Sequence[BVH], accurate: bool = True) -> list:
        """
        C x T nested list of (N, 3) float32 point arrays — the intersection points of every candidate/target pair. An empty (0, 3) array means no contact.
        """
    @staticmethod
    def intersect_pairs(a: BVH, b: BVH, m1: Matrix4 = ..., m2: Matrix4 = ..., accurate: bool = True) -> tuple[numpy.typing.NDArray[numpy.int32], numpy.typing.NDArray[numpy.int32], numpy.typing.NDArray[numpy.float32]]:
        """
        As intersect(), plus which triangles met: (idx_a, idx_b, points). The indices are -1 when accurate=False, which reports nodes rather than triangles.
        """
    @staticmethod
    def intersects(a: BVH, b: BVH, m1: Matrix4 = ..., m2: Matrix4 = ...) -> bool:
        """
        Do the two surfaces touch? Exact at the triangle level, early-exiting on the first hit.
        """
    @staticmethod
    def intersects_many(candidates: collections.abc.Sequence[BVH], targets: collections.abc.Sequence[BVH]) -> numpy.typing.NDArray[numpy.bool]:
        """
        (C, T) bool array: does candidate i touch target j?
        """
    @staticmethod
    def segments_hit_many(targets: collections.abc.Sequence[BVH], starts: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], ends: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.bool]:
        """
        (N, T) bool array: does the straight segment starts[i] -> ends[i] cross a triangle of target j? Every segment against every target in parallel (first hit only). A segment wholly inside a closed mesh crosses nothing: test its ends for that separately.
        """
    def __init__(self, max_triangles_per_node: typing.SupportsInt | typing.SupportsIndex = 8, max_subdivisions: typing.SupportsInt | typing.SupportsIndex = 10) -> None:
        """
        max_triangles_per_node is the leaf size; smaller gives a deeper tree that prunes harder.
        """
    def __repr__(self) -> str:
        ...
    def bounding_box(self) -> Box3:
        """
        Root bounds, in the BVH's own space.
        """
    def build(self, geometry: BufferGeometry) -> None:
        """
        Build from a BufferGeometry (indexed or a raw soup). The triangles are COPIED, so the geometry may be dropped afterwards.
        """
    def build_arrays(self, positions: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], indices: typing.Annotated[numpy.typing.ArrayLike, numpy.uint32] | None = None) -> None:
        """
        Build from raw arrays: `positions` flat or (N, 3) float, `indices` a flat or (M, 3) uint32 triangle list, or None for a soup (three consecutive vertices per triangle) — the layout of BufferGeometry.get_attribute('position') / get_index().
        """
    def closest_point(self, point: Vector3, max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> PointHit | None:
        """
        The nearest place on any triangle within max_distance, or None. The point is in the BVH's own space.
        """
    def collect_boxes(self, leaves_only: bool = False) -> list[Box3]:
        """
        Every node's box, for debug visualisation.
        """
    def intersect_box(self, box: Box3, matrix: Matrix4 = ...) -> list[int]:
        """
        Indices of the triangles whose boxes overlap `box`.
        """
    def raycast(self, ray: Ray, max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> RayHit | None:
        """
        Closest hit, or None. The ray is in the BVH's own space.
        """
    def raycast_any(self, ray: Ray, max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> bool:
        """
        Early-out occlusion query: is anything hit within max_distance?
        """
    @property
    def triangle_count(self) -> int:
        ...
class Background:
    @typing.overload
    def __init__(self, color: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, color: Color) -> None:
        ...
    @typing.overload
    def __init__(self, texture: Texture) -> None:
        ...
    def is_color(self) -> bool:
        ...
    def is_texture(self) -> bool:
        ...
class BakePose:
    """
    One capture viewpoint for bake_surface. `fov` is vertical degrees; the bake renders at the renderer's own framebuffer extent, so the horizontal field follows from its aspect.
    """
    position: Vector3
    target: Vector3
    up: Vector3
    def __init__(self, position: Vector3, target: Vector3, up: Vector3 = ..., fov: typing.SupportsFloat | typing.SupportsIndex = 55.0) -> None:
        ...
    @property
    def fov(self) -> float:
        ...
    @fov.setter
    def fov(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class BarkStyle:
    """
    Members:
    
      Furrowed
    
      Plated
    
      Papery
    """
    Furrowed: typing.ClassVar[BarkStyle]  # value = <BarkStyle.Furrowed: 0>
    Papery: typing.ClassVar[BarkStyle]  # value = <BarkStyle.Papery: 2>
    Plated: typing.ClassVar[BarkStyle]  # value = <BarkStyle.Plated: 1>
    __members__: typing.ClassVar[dict[str, BarkStyle]]  # value = {'Furrowed': <BarkStyle.Furrowed: 0>, 'Plated': <BarkStyle.Plated: 1>, 'Papery': <BarkStyle.Papery: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BirdPlumage:
    leg: Color
    def __init__(self) -> None:
        ...
    @property
    def back(self) -> Color:
        """
        dorsal colour (LINEAR rgb; multiplies albedo)
        """
    @back.setter
    def back(self, arg0: Color) -> None:
        ...
    @property
    def belly(self) -> Color:
        """
        ventral colour
        """
    @belly.setter
    def belly(self, arg0: Color) -> None:
        ...
    @property
    def cap(self) -> Color:
        """
        crown + bill
        """
    @cap.setter
    def cap(self, arg0: Color) -> None:
        ...
    @property
    def cap_strength(self) -> float:
        ...
    @cap_strength.setter
    def cap_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lightness_jitter(self) -> float:
        ...
    @lightness_jitter.setter
    def lightness_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tail_band_dark(self) -> float:
        ...
    @tail_band_dark.setter
    def tail_band_dark(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wingtip_dark(self) -> float:
        """
        0..1 multiplier at the primaries
        """
    @wingtip_dark.setter
    def wingtip_dark(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class BirdRole:
    """
    Members:
    
      Follower
    
      Leader
    
      Loner
    """
    Follower: typing.ClassVar[BirdRole]  # value = <BirdRole.Follower: 0>
    Leader: typing.ClassVar[BirdRole]  # value = <BirdRole.Leader: 1>
    Loner: typing.ClassVar[BirdRole]  # value = <BirdRole.Loner: 2>
    __members__: typing.ClassVar[dict[str, BirdRole]]  # value = {'Follower': <BirdRole.Follower: 0>, 'Leader': <BirdRole.Leader: 1>, 'Loner': <BirdRole.Loner: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BirdShape:
    def __init__(self) -> None:
        ...
    @property
    def body_length(self) -> float:
        """
        m, bill tip to tail tip
        """
    @body_length.setter
    def body_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def body_radius(self) -> float:
        """
        m, max half-width of the body spindle
        """
    @body_radius.setter
    def body_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tail_fork(self) -> float:
        """
        -1 forked .. +1 wedge; 0 = square
        """
    @tail_fork.setter
    def tail_fork(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wing_span(self) -> float:
        """
        m, tip to tip, fully extended
        """
    @wing_span.setter
    def wing_span(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class BirdSpecies:
    """
    Members:
    
      Songbird
    
      HerringGull
    """
    HerringGull: typing.ClassVar[BirdSpecies]  # value = <BirdSpecies.HerringGull: 1>
    Songbird: typing.ClassVar[BirdSpecies]  # value = <BirdSpecies.Songbird: 0>
    __members__: typing.ClassVar[dict[str, BirdSpecies]]  # value = {'Songbird': <BirdSpecies.Songbird: 0>, 'HerringGull': <BirdSpecies.HerringGull: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BirdState:
    """
    Members:
    
      Cruise
    
      Approach
    
      Flare
    
      Perched
    
      Launch
    
      Evade
    """
    Approach: typing.ClassVar[BirdState]  # value = <BirdState.Approach: 1>
    Cruise: typing.ClassVar[BirdState]  # value = <BirdState.Cruise: 0>
    Evade: typing.ClassVar[BirdState]  # value = <BirdState.Evade: 5>
    Flare: typing.ClassVar[BirdState]  # value = <BirdState.Flare: 2>
    Launch: typing.ClassVar[BirdState]  # value = <BirdState.Launch: 4>
    Perched: typing.ClassVar[BirdState]  # value = <BirdState.Perched: 3>
    __members__: typing.ClassVar[dict[str, BirdState]]  # value = {'Cruise': <BirdState.Cruise: 0>, 'Approach': <BirdState.Approach: 1>, 'Flare': <BirdState.Flare: 2>, 'Perched': <BirdState.Perched: 3>, 'Launch': <BirdState.Launch: 4>, 'Evade': <BirdState.Evade: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Blending:
    """
    Members:
    
      NoBlending
    
      Normal
    
      Additive
    
      Subtractive
    
      Multiply
    
      Custom
    """
    Additive: typing.ClassVar[Blending]  # value = <Blending.Additive: 2>
    Custom: typing.ClassVar[Blending]  # value = <Blending.Custom: 5>
    Multiply: typing.ClassVar[Blending]  # value = <Blending.Multiply: 4>
    NoBlending: typing.ClassVar[Blending]  # value = <Blending.NoBlending: 0>
    Normal: typing.ClassVar[Blending]  # value = <Blending.Normal: 1>
    Subtractive: typing.ClassVar[Blending]  # value = <Blending.Subtractive: 3>
    __members__: typing.ClassVar[dict[str, Blending]]  # value = {'NoBlending': <Blending.NoBlending: 0>, 'Normal': <Blending.Normal: 1>, 'Additive': <Blending.Additive: 2>, 'Subtractive': <Blending.Subtractive: 3>, 'Multiply': <Blending.Multiply: 4>, 'Custom': <Blending.Custom: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BokehPass(Pass):
    """
    Depth of field.
    """
    def __init__(self, scene: Scene, camera: Camera, focus: typing.SupportsFloat | typing.SupportsIndex = 1.0, aperture: typing.SupportsFloat | typing.SupportsIndex = 0.02500000037252903, maxblur: typing.SupportsFloat | typing.SupportsIndex = 0.009999999776482582) -> None:
        ...
    @property
    def aperture(self) -> float:
        """
        Larger is shallower (less in focus).
        """
    @aperture.setter
    def aperture(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def aspect(self) -> float:
        ...
    @aspect.setter
    def aspect(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def focus(self) -> float:
        """
        Distance to the focus plane along the view axis.
        """
    @focus.setter
    def focus(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def maxblur(self) -> float:
        """
        Ceiling on the blur radius, in UV units.
        """
    @maxblur.setter
    def maxblur(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Bone(Object3D):
    def __init__(self) -> None:
        ...
class Box3:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: Box3) -> bool:
        ...
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, min: Vector3, max: Vector3) -> None:
        ...
    def contains_point(self, point: Vector3) -> bool:
        ...
    def get_center(self) -> Vector3:
        ...
    def get_size(self) -> Vector3:
        ...
    def is_empty(self) -> bool:
        ...
    def max(self) -> Vector3:
        ...
    def min(self) -> Vector3:
        ...
    def set_from_object(self, object: typing.Any, precise: bool = False) -> Box3:
        ...
class Box3Helper(LineSegments):
    def __init__(self, box: Box3, color: Color = ...) -> None:
        ...
class BoxGeometry(BufferGeometry):
    def __init__(self, width: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 1.0, depth: typing.SupportsFloat | typing.SupportsIndex = 1.0, width_segments: typing.SupportsInt | typing.SupportsIndex = 1, height_segments: typing.SupportsInt | typing.SupportsIndex = 1, depth_segments: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        ...
    @property
    def depth(self) -> float:
        ...
    @property
    def height(self) -> float:
        ...
    @property
    def width(self) -> float:
        ...
class BoxHelper(LineSegments):
    def __init__(self, object: typing.Any, color: Color = ...) -> None:
        ...
    def set_from_object(self, object: typing.Any) -> BoxHelper:
        ...
    def update(self) -> None:
        ...
class BranchingMode:
    """
    Members:
    
      Colonise
    
      Whorl
    
      Bush
    """
    Bush: typing.ClassVar[BranchingMode]  # value = <BranchingMode.Bush: 2>
    Colonise: typing.ClassVar[BranchingMode]  # value = <BranchingMode.Colonise: 0>
    Whorl: typing.ClassVar[BranchingMode]  # value = <BranchingMode.Whorl: 1>
    __members__: typing.ClassVar[dict[str, BranchingMode]]  # value = {'Colonise': <BranchingMode.Colonise: 0>, 'Whorl': <BranchingMode.Whorl: 1>, 'Bush': <BranchingMode.Bush: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class BufferGeometry:
    name: str
    def __init__(self) -> None:
        ...
    def apply_matrix4(self, matrix: Matrix4) -> BufferGeometry:
        ...
    def attribute_names(self) -> list[str]:
        """
        Sorted names of the attributes this geometry carries.
        """
    def center(self) -> BufferGeometry:
        ...
    def compute_bounding_box(self) -> None:
        ...
    def compute_bounding_sphere(self) -> None:
        ...
    def compute_vertex_normals(self) -> None:
        ...
    def dispose(self) -> None:
        ...
    def get_attribute(self, name: str) -> numpy.typing.NDArray[numpy.float32] | None:
        """
        Read a float attribute back as an (N, item_size) float32 array, or None if the geometry has no attribute of that name. Returns a copy.
        """
    def get_index(self) -> numpy.typing.NDArray[numpy.uint32] | None:
        """
        Read the index buffer back as a flat uint32 array, or None if the geometry is non-indexed (a triangle soup, which is what an STL always is).
        """
    def rotate_x(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> BufferGeometry:
        ...
    def rotate_y(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> BufferGeometry:
        ...
    def rotate_z(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> BufferGeometry:
        ...
    def scale(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> BufferGeometry:
        ...
    def set_attribute(self, name: str, data: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> BufferGeometry:
        ...
    def set_draw_range(self, start: typing.SupportsInt | typing.SupportsIndex, count: typing.SupportsInt | typing.SupportsIndex) -> BufferGeometry:
        """
        Render only vertices [start, start+count). Use with a fixed-capacity attribute + update_attribute.
        """
    def set_from_points(self, points: collections.abc.Sequence[Vector3]) -> BufferGeometry:
        ...
    def set_index(self, data: typing.Any) -> BufferGeometry:
        """
        Give this geometry an index buffer, so its vertices can be shared between faces. Accepts a flat or (M, 3) integer array. Validated against the vertex count of the attributes already set, so set_attribute first. Sets the draw range to the whole index buffer; once indexed, a later set_attribute leaves the draw range alone. Raises ValueError for an index that is not an integer or does not fit in 32 bits.
        """
    def to_non_indexed(self) -> BufferGeometry:
        """
        A new geometry with the index resolved into duplicated vertices (a triangle soup).
        """
    def translate(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> BufferGeometry:
        ...
    def update_attribute(self, name: str, data: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> BufferGeometry:
        ...
class Buggy(Group):
    """
    A 4x4 for rough ground: two seats in a roll cage, long-travel suspension, an engine behind the seats. Every part of it is computed. It stands with the ground under its middle at its origin and faces +z, with the driver's seat on the left, +x. BuggyDrive drives it without a physics engine and BuggyPhysics in a PhysxWorld.
    """
    class Corner:
        """
        The order of the wheels, wherever there are four of something.
        
        Members:
        
          FrontLeft
        
          FrontRight
        
          RearLeft
        
          RearRight
        """
        FrontLeft: typing.ClassVar[Buggy.Corner]  # value = <Corner.FrontLeft: 0>
        FrontRight: typing.ClassVar[Buggy.Corner]  # value = <Corner.FrontRight: 1>
        RearLeft: typing.ClassVar[Buggy.Corner]  # value = <Corner.RearLeft: 2>
        RearRight: typing.ClassVar[Buggy.Corner]  # value = <Corner.RearRight: 3>
        __members__: typing.ClassVar[dict[str, Buggy.Corner]]  # value = {'FrontLeft': <Corner.FrontLeft: 0>, 'FrontRight': <Corner.FrontRight: 1>, 'RearLeft': <Corner.RearLeft: 2>, 'RearRight': <Corner.RearRight: 3>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    class Pose:
        """
        Where its wheels, its pedals and its needles are.
        """
        class Wheel:
            def __init__(self, lift: typing.SupportsFloat | typing.SupportsIndex = 0.0, steer: typing.SupportsFloat | typing.SupportsIndex = 0.0, spin: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
                ...
            @property
            def lift(self) -> float:
                """
                Up from where it is on level ground, -Buggy.DROOP to Buggy.BUMP.
                """
            @lift.setter
            def lift(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def spin(self) -> float:
                """
                Radians, rolling forwards.
                """
            @spin.setter
            def spin(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def steer(self) -> float:
                """
                Radians, to the left.
                """
            @steer.setter
            def steer(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        def __init__(self, wheels: typing.Annotated[collections.abc.Sequence[Buggy.Pose.Wheel], "FixedSize(4)"] | None = None, throttle: typing.SupportsFloat | typing.SupportsIndex = 0.0, brake: typing.SupportsFloat | typing.SupportsIndex = 0.0, reverse: bool = False, speed: typing.SupportsFloat | typing.SupportsIndex = 0.0, revs: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
            """
            Without `wheels` all four are as on level ground.
            """
        @property
        def brake(self) -> float:
            """
            0 to 1, of the pedal; it lights the brake lamps.
            """
        @brake.setter
        def brake(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def reverse(self) -> bool:
            """
            The lamps for it.
            """
        @reverse.setter
        def reverse(self, arg0: bool) -> None:
            ...
        @property
        def revs(self) -> float:
            """
            0 to 1 of what the engine turns at most, on the dial.
            """
        @revs.setter
        def revs(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def speed(self) -> float:
            """
            m/s, on the dial.
            """
        @speed.setter
        def speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def throttle(self) -> float:
            """
            0 to 1, of the pedal.
            """
        @throttle.setter
        def throttle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wheels(self) -> typing.Annotated[list[Buggy.Pose.Wheel], "FixedSize(4)"]:
            """
            Four, in the order of Buggy.Corner. Assign the whole list.
            """
        @wheels.setter
        def wheels(self, arg0: typing.Annotated[collections.abc.Sequence[Buggy.Pose.Wheel], "FixedSize(4)"]) -> None:
            ...
    BUMP: typing.ClassVar[float] = 0.25
    CLEARANCE: typing.ClassVar[float] = 0.36000001430511475
    DROOP: typing.ClassVar[float] = 0.15000000596046448
    HUB_HEIGHT: typing.ClassVar[float] = 0.38999998569488525
    MASS: typing.ClassVar[float] = 1100.0
    MAX_STEER: typing.ClassVar[float] = 0.5600000023841858
    TRACK: typing.ClassVar[float] = 1.600000023841858
    WHEELBASE: typing.ClassVar[float] = 2.5
    WHEEL_RADIUS: typing.ClassVar[float] = 0.41999998688697815
    WHEEL_WIDTH: typing.ClassVar[float] = 0.30000001192092896
    @staticmethod
    def colliders() -> list[ColliderBox]:
        """
        ColliderBoxes that stand in for the body, without the wheels, in the car's frame. BuggyPhysics needs no help with them: they are for a car that only stands there.
        """
    def __init__(self, paint: Color = ..., frame: Color = ..., accent: Color = ..., springs: Color = ..., roof: bool = True, spare_wheel: bool = True, flag: bool = True) -> None:
        """
        `frame` is the colour of the cage and the suspension, `accent` that of the anodised parts. The roof has a bar of lamps, and the flag is on a whip.
        """
    def hub(self, corner: Buggy.Corner) -> Vector3:
        """
        Where a wheel's centre is, in the car's frame.
        """
    def pose(self) -> Buggy.Pose:
        """
        A copy: hand it to set_pose() after a change.
        """
    def set_pose(self, pose: Buggy.Pose) -> None:
        """
        Moves the wheels, and the arms, springs, shafts and the steering wheel with them. Whatever drives the car does this.
        """
    def shade(self, ground: Material) -> None:
        """
        Darkens the ground under the car by as much of the sky as it hides, for GLRenderer: give it the ground's material, after any grain that has. VulkanRenderer traces that and takes no notice.
        """
    @property
    def headlights(self) -> bool:
        """
        The lamps in the nose and on the roof, with their beams.
        """
    @headlights.setter
    def headlights(self, arg1: bool) -> None:
        ...
    @property
    def steering_wheel_angle(self) -> float:
        """
        Radians to the left.
        """
class BuggyDrive(DrivenBuggy):
    """
    Drives a Buggy over the meshes of a scene, without a physics engine. The meshes stay where they are and give way to nothing: for things that move see BuggyPhysics, which drives the same. The car is to be a child of the scene, or of something at the origin.
    """
    def __init__(self, car: Buggy, settings: BuggyDynamics.Settings = ...) -> None:
        ...
    def add_collider(self, object: Object3D, grip: typing.SupportsFloat | typing.SupportsIndex = 1.0, recursive: bool = True) -> None:
        """
        Something to drive on and to run into: every mesh under `object`, where it is now, but not the car itself. The triangles are copied: add it again after moving it. `grip` is what tyres find on it: 1 on rock and dry soil, 0.6 on loose gravel, 0.15 on ice.
        """
    def remove_collider(self, object: Object3D) -> None:
        ...
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Drives on by dt and moves the car.
        """
class BuggyDust(Group):
    """
    What the wheels of a buggy throw up on dry ground: a cloud that hangs behind it, and grit where a wheel spins or slides. It is to be a child of the scene, or of something at the origin.
    """
    def __init__(self, color: Color = ..., amount: typing.SupportsFloat | typing.SupportsIndex = 1.0, wind: Vector3 = ..., ground: collections.abc.Callable[[Vector3], float] = None) -> None:
        """
        ground(place) -> how dusty it is there, 0 to 1. Without it, it is the same everywhere.
        """
    def clear(self) -> None:
        """
        All of it gone at once, for a car that was put somewhere else.
        """
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex, dynamics: BuggyDynamics) -> None:
        """
        Once the car has moved: update(dt, drive.dynamics).
        """
    @property
    def amount(self) -> float:
        """
        0 none, 1 dry soil and gravel.
        """
    @amount.setter
    def amount(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def color(self) -> Color:
        """
        Of the ground, dry.
        """
    @color.setter
    def color(self, arg1: Color) -> None:
        ...
    @property
    def wind(self) -> Vector3:
        """
        m/s.
        """
    @wind.setter
    def wind(self, arg1: Vector3) -> None:
        ...
class BuggyDynamics:
    """
    How a buggy moves, of the one that a BuggyDrive or a BuggyPhysics drives.
    """
    class Body:
        """
        The car as a body, in the world.
        """
        rotation: Quaternion
        @property
        def position(self) -> Vector3:
            """
            Of its origin, on the ground under its middle.
            """
        @position.setter
        def position(self, arg0: Vector3) -> None:
            ...
        @property
        def spin(self) -> Vector3:
            """
            Radians per second, about the world's axes.
            """
        @spin.setter
        def spin(self, arg0: Vector3) -> None:
            ...
        @property
        def velocity(self) -> Vector3:
            """
            Of the centre of mass.
            """
        @velocity.setter
        def velocity(self, arg0: Vector3) -> None:
            ...
    class Settings:
        def __init__(self, power: typing.SupportsFloat | typing.SupportsIndex = 65.0, pull: typing.SupportsFloat | typing.SupportsIndex = 4.0, top_speed: typing.SupportsFloat | typing.SupportsIndex = 28.0, grip: typing.SupportsFloat | typing.SupportsIndex = 1.149999976158142, ride: typing.SupportsFloat | typing.SupportsIndex = 1.2000000476837158, damping: typing.SupportsFloat | typing.SupportsIndex = 1.0, anti_roll: typing.SupportsFloat | typing.SupportsIndex = 1.0, rear_drive: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579, help: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579, gravity: typing.SupportsFloat | typing.SupportsIndex = 9.8100004196167) -> None:
            ...
        @property
        def anti_roll(self) -> float:
            """
            Likewise.
            """
        @anti_roll.setter
        def anti_roll(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def damping(self) -> float:
            """
            A share of what suits it.
            """
        @damping.setter
        def damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def gravity(self) -> float:
            ...
        @gravity.setter
        def gravity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def grip(self) -> float:
            """
            Of the tyres, on ground that has none of its own.
            """
        @grip.setter
        def grip(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def help(self) -> float:
            """
            How much the car helps, 0 to 1: holds its tail, eases off the gas in a bend and lands a jump on four wheels.
            """
        @help.setter
        def help(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def power(self) -> float:
            """
            kW
            """
        @power.setter
        def power(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def pull(self) -> float:
            """
            m/s2 that full throttle speeds it up by, as long as the power lasts.
            """
        @pull.setter
        def pull(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def rear_drive(self) -> float:
            """
            The rear wheels' share of the drive.
            """
        @rear_drive.setter
        def rear_drive(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ride(self) -> float:
            """
            Hz that the body rises and falls at on its springs: lower is softer.
            """
        @ride.setter
        def ride(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def top_speed(self) -> float:
            """
            m/s
            """
        @top_speed.setter
        def top_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Wheel:
        """
        What a wheel does.
        """
        @property
        def contact(self) -> Vector3:
            """
            Where it touches the ground, in the world.
            """
        @property
        def grounded(self) -> bool:
            ...
        @property
        def lift(self) -> float:
            """
            Up from where it is on level ground.
            """
        @property
        def load(self) -> float:
            """
            N, on the ground.
            """
        @property
        def normal(self) -> Vector3:
            """
            Of the ground there.
            """
        @property
        def slide(self) -> float:
            """
            m/s of the tread over the ground.
            """
        @property
        def speed(self) -> float:
            """
            Radians per second.
            """
        @property
        def spin(self) -> float:
            """
            Radians, rolling forwards.
            """
        @property
        def steer(self) -> float:
            """
            Radians, to the left.
            """
    body: BuggyDynamics.Body
    def steer_to(self, place: Vector3) -> float:
        """
        What to steer with to drive through `place`, for a driver who follows a way: aim at a point of it as far ahead as the car goes in half a second and a few metres.
        """
    @property
    def acceleration(self) -> Vector3:
        """
        What a driver feels, m/s2 in the car's axes and without gravity, eased.
        """
    @property
    def brake(self) -> float:
        ...
    @property
    def revs(self) -> float:
        """
        0 to 1 of what the engine turns at most.
        """
    @property
    def settings(self) -> BuggyDynamics.Settings:
        """
        They may change at any time.
        """
    @settings.setter
    def settings(self, arg0: BuggyDynamics.Settings) -> None:
        ...
    @property
    def speed(self) -> float:
        """
        m/s along its nose, over the ground.
        """
    @property
    def throttle(self) -> float:
        ...
    @property
    def wheels(self) -> typing.Annotated[list[BuggyDynamics.Wheel], "FixedSize(4)"]:
        """
        Four, in the order of Buggy.Corner: copies, as they are now.
        """
    @property
    def wheels_on_ground(self) -> int:
        ...
class BuggyInput:
    """
    What the driver does.
    """
    handbrake: bool
    def __init__(self, throttle: typing.SupportsFloat | typing.SupportsIndex = 0.0, steer: typing.SupportsFloat | typing.SupportsIndex = 0.0, handbrake: bool = False) -> None:
        ...
    @property
    def steer(self) -> float:
        """
        1 is all the way to the left, -1 to the right.
        """
    @steer.setter
    def steer(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def throttle(self) -> float:
        """
        1 is full throttle. Below 0 it brakes, and once it stands it backs away.
        """
    @throttle.setter
    def throttle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class BuggyPhysics(DrivenBuggy):
    """
    Drives a Buggy in a PhysxWorld, over everything that has a body there, and into it. It drives as BuggyDrive does, whose springs and tyres it has: PhysX says what the wheels stand on and what the body runs into. Every frame: set `input`, world.step(dt), update(). The car is to be a child of the scene, or of something at the origin, and is out of the world again when this is gone.
    """
    def __init__(self, world: PhysxWorld, car: Buggy, settings: BuggyDynamics.Settings = ...) -> None:
        ...
    def update(self) -> None:
        """
        After world.step(), which has moved the car: turns its wheels and shows what they do.
        """
    @property
    def body(self) -> RigidBody:
        """
        What stands in for it in the world.
        """
class Camera(Object3D):
    def update_projection_matrix(self) -> None:
        ...
    @property
    def far(self) -> float:
        ...
    @far.setter
    def far(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def far_plane(self) -> float:
        ...
    @far_plane.setter
    def far_plane(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def matrix_world_inverse(self) -> Matrix4:
        ...
    @property
    def near(self) -> float:
        ...
    @near.setter
    def near(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def near_plane(self) -> float:
        ...
    @near_plane.setter
    def near_plane(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def projection_matrix(self) -> Matrix4:
        ...
    @property
    def projection_matrix_inverse(self) -> Matrix4:
        ...
    @property
    def zoom(self) -> float:
        ...
    @zoom.setter
    def zoom(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class CameraHelper(LineSegments):
    def __init__(self, camera: Camera) -> None:
        ...
    def update(self) -> None:
        ...
class Canvas:
    def __init__(self, title: str = 'threepp', width: typing.SupportsInt | typing.SupportsIndex = -1, height: typing.SupportsInt | typing.SupportsIndex = -1, antialiasing: typing.SupportsInt | typing.SupportsIndex = 4, vsync: bool = True, resizable: bool = True, headless: bool = False, fullscreen: bool = False, position: tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex] | None = None, fast_exit: bool = False, exit_on_escape: bool = True) -> None:
        """
        A window (or a hidden surface when headless=True). width/height default to half the primary monitor. fullscreen=True gives BORDERLESS windowed fullscreen: an undecorated, non-resizable window covering the primary monitor, which ignores width/height and resizable. It never changes the display mode, so alt-tab behaves like any other window. headless=True wins over it (there is no window to show). position=(x, y) places the window in screen coordinates instead of letting the OS choose (ignored with fullscreen=True; no-op on Wayland). fast_exit=True makes a VulkanRenderer on this canvas leave its device to process exit even when it is deleted mid-script; a renderer that dies with the interpreter does so anyway. exit_on_escape=False stops ESC from closing the window, for apps that use ESC themselves (a game's back / pause key); the key still reaches on_key_pressed.
        """
    def animate(self, callback: collections.abc.Callable[[], None]) -> None:
        """
        Run the render loop, calling callback() every frame until the window closes.
        """
    def animate_once(self, callback: collections.abc.Callable[[], None]) -> bool:
        """
        Render a single frame; returns False when the app should quit.
        """
    def aspect(self) -> float:
        ...
    def close(self) -> None:
        ...
    def cursor_mode(self) -> str:
        """
        The cursor mode set_cursor_mode last set: 'normal', 'hidden' or 'disabled'.
        """
    def is_key_down(self, key: str) -> bool:
        """
        Poll whether a key is currently held — e.g. 'W','A','S','D','SPACE','UP','LEFT'. Query per-frame for continuous controls (WASD driving). False while a tp.ui field, menu or dialog has the keyboard; never sticks.
        """
    def is_open(self) -> bool:
        ...
    def mouse_position(self) -> tuple[float, float]:
        """
        The last cursor position over the window as (x, y) window pixels, origin top-left; (0.0, 0.0) until the cursor first moves over the window. Tracked even while a UI captures the mouse.
        """
    def on_key_pressed(self, callback: collections.abc.Callable[[str, typing.SupportsInt | typing.SupportsIndex], None]) -> int:
        """
        Register callback(key, mods), called once when a key goes down. key is the name is_key_down takes ('W', 'SPACE', 'UP', 'KP8', 'SHIFT', 'F1', ...); mods is the modifier bitmask (1 shift, 2 ctrl, 4 alt, 8 super). Returns an id for remove_key_listener.
        """
    def on_key_released(self, callback: collections.abc.Callable[[str, typing.SupportsInt | typing.SupportsIndex], None]) -> int:
        """
        Register callback(key, mods), called when a key is released. Same key names and mods bitmask as on_key_pressed. Returns an id for remove_key_listener.
        """
    def on_key_repeat(self, callback: collections.abc.Callable[[str, typing.SupportsInt | typing.SupportsIndex], None]) -> int:
        """
        Register callback(key, mods), called on the OS key auto-repeat while a key is held. Same key names and mods bitmask as on_key_pressed. Returns an id for remove_key_listener.
        """
    def on_mouse_down(self, callback: collections.abc.Callable[[typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], None]) -> int:
        """
        Register callback(button, x, y), called when a mouse button goes down (0 left, 1 right, 2 middle). x, y are window pixels, origin top-left, matching size(); NDC for Raycaster.set_from_camera is nx = 2*x/w - 1, ny = 1 - 2*y/h. Returns an id for remove_mouse_listener.
        """
    def on_mouse_move(self, callback: collections.abc.Callable[[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], None]) -> int:
        """
        Register callback(x, y), called when the cursor moves over the window. x, y are window pixels, origin top-left; NDC is nx = 2*x/w - 1, ny = 1 - 2*y/h. Returns an id for remove_mouse_listener.
        """
    def on_mouse_up(self, callback: collections.abc.Callable[[typing.SupportsInt | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], None]) -> int:
        """
        Register callback(button, x, y), called when a mouse button is released. Same buttons and window-pixel coordinates as on_mouse_down. Returns an id for remove_mouse_listener.
        """
    def on_mouse_wheel(self, callback: collections.abc.Callable[[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], None]) -> int:
        """
        Register callback(dx, dy), called on scroll; dy > 0 scrolls up/away, in wheel notches (fractional on touchpads). Returns an id for remove_mouse_listener.
        """
    def on_window_resize(self, callback: collections.abc.Callable[[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex], None]) -> int:
        """
        Register callback(width, height), called when the window is resized. Use it to update the camera aspect (+ update_projection_matrix) and the renderer size. Returns an id for remove_window_resize_listener.
        """
    def position(self) -> tuple[int, int]:
        ...
    def remove_key_listener(self, id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Remove a key callback by the id its on_key_* call returned; an unknown id is ignored.
        """
    def remove_mouse_listener(self, id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Remove a mouse callback by the id its on_mouse_* call returned; an unknown id is ignored.
        """
    def remove_window_resize_listener(self, id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Remove a resize callback by the id on_window_resize returned; an unknown id is ignored.
        """
    def set_cursor_mode(self, mode: str) -> None:
        """
        What the cursor does over the window: 'normal'; 'hidden' (invisible over the window); 'disabled' (hidden and grabbed, for mouse look: mouse_position and on_mouse_move then report unbounded virtual positions, so a frame's look is the difference of two; raw motion where the platform has it). No-op headless.
        """
    def set_exit_on_escape(self, value: bool) -> None:
        """
        Switch whether ESC closes the window (default True; see the exit_on_escape argument).
        """
    def set_position(self, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Move the window's outer top-left corner (title bar included) to (x, y) in screen coordinates — (0, 0) keeps the whole window on screen. No-op on Wayland.
        """
    def set_size(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def size(self) -> tuple[int, int]:
        ...
    @property
    def fullscreen(self) -> bool:
        """
        Borderless windowed fullscreen, switchable at run time: True drops the decorations and covers the monitor under the window; False brings back the decorations, size and position it had. The display mode never changes, and on_window_resize callbacks fire as for any resize. On a headless canvas the request is recorded and nothing is shown.
        """
    @fullscreen.setter
    def fullscreen(self, arg1: bool) -> None:
        ...
    @property
    def graphics_api(self) -> str:
        ...
class CapsuleGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 0.5, length: typing.SupportsFloat | typing.SupportsIndex = 1.0, cap_segments: typing.SupportsInt | typing.SupportsIndex = 8, radial_segments: typing.SupportsInt | typing.SupportsIndex = 16) -> None:
        ...
    @property
    def length(self) -> float:
        ...
    @property
    def radius(self) -> float:
        ...
class CatmullRomCurve3(Curve3):
    class CurveType:
        """
        Members:
        
          centripetal
        
          chordal
        
          catmullrom
        """
        __members__: typing.ClassVar[dict[str, CatmullRomCurve3.CurveType]]  # value = {'centripetal': <CurveType.centripetal: 0>, 'chordal': <CurveType.chordal: 1>, 'catmullrom': <CurveType.catmullrom: 2>}
        catmullrom: typing.ClassVar[CatmullRomCurve3.CurveType]  # value = <CurveType.catmullrom: 2>
        centripetal: typing.ClassVar[CatmullRomCurve3.CurveType]  # value = <CurveType.centripetal: 0>
        chordal: typing.ClassVar[CatmullRomCurve3.CurveType]  # value = <CurveType.chordal: 1>
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    catmullrom: typing.ClassVar[CatmullRomCurve3.CurveType]  # value = <CurveType.catmullrom: 2>
    centripetal: typing.ClassVar[CatmullRomCurve3.CurveType]  # value = <CurveType.centripetal: 0>
    chordal: typing.ClassVar[CatmullRomCurve3.CurveType]  # value = <CurveType.chordal: 1>
    closed: bool
    curve_type: CatmullRomCurve3.CurveType
    @staticmethod
    def from_array(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], closed: bool = False, curve_type: CatmullRomCurve3.CurveType = CatmullRomCurve3.CurveType.centripetal, tension: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> CatmullRomCurve3:
        """
        The constructor with `points` as an (N, 3) float array instead of a list of Vector3.
        """
    def __init__(self, points: collections.abc.Sequence[Vector3] = [], closed: bool = False, curve_type: CatmullRomCurve3.CurveType = CatmullRomCurve3.CurveType.centripetal, tension: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def points(self) -> list[Vector3]:
        """
        A list COPY in both directions: assign the property to change it; appending to, or indexing into, what the getter returned changes nothing.
        """
    @points.setter
    def points(self, arg1: collections.abc.Sequence[Vector3]) -> None:
        ...
    @property
    def tension(self) -> float:
        ...
    @tension.setter
    def tension(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class CharacterController:
    """
    Moves an upright body through the meshes it is given: walking, running, crouching and jumping, up stairs and slopes, sliding along walls. No physics engine needed.
    """
    class Climbable:
        """
        A ladder to climb, in the scene, for one that is no Ladder.
        """
        class Landing:
            """
            Level with the top of the last rung, with a handrail on both sides to walk between.
            """
            def __init__(self) -> None:
                ...
            @property
            def gap(self) -> float:
                """
                From the rungs to its edge.
                """
            @gap.setter
            def gap(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def rail_height(self) -> float:
                ...
            @rail_height.setter
            def rail_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def rail_offset(self) -> float:
                ...
            @rail_offset.setter
            def rail_offset(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def rail_radius(self) -> float:
                ...
            @rail_radius.setter
            def rail_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        def __init__(self) -> None:
            ...
        @property
        def first(self) -> float:
            """
            From the foot along the ladder to the middle of the lowest rung.
            """
        @first.setter
        def first(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def foot(self) -> Vector3:
            """
            On the floor, half way between the stiles and in line with the rungs.
            """
        @foot.setter
        def foot(self, arg0: Vector3) -> None:
            ...
        @property
        def landing(self) -> CharacterController.Climbable.Landing | None:
            """
            None: it leads nowhere, up and down again.
            """
        @landing.setter
        def landing(self, arg0: CharacterController.Climbable.Landing | None) -> None:
            ...
        @property
        def lean(self) -> float:
            """
            From upright, the top away from the climber; radians.
            """
        @lean.setter
        def lean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def radius(self) -> float:
            """
            A rung's.
            """
        @radius.setter
        def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def rungs(self) -> int:
            ...
        @rungs.setter
        def rungs(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def spacing(self) -> float:
            """
            From there to the next one.
            """
        @spacing.setter
        def spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def width(self) -> float:
            """
            Clear, between the stiles.
            """
        @width.setter
        def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def yaw(self) -> float:
            """
            The way the climber faces.
            """
        @yaw.setter
        def yaw(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Facing:
        """
        Members:
        
          Movement : Turns towards where it is going.
        
          View : Always faces along the view, and steps sideways and backwards.
        """
        Movement: typing.ClassVar[CharacterController.Facing]  # value = <Facing.Movement: 0>
        View: typing.ClassVar[CharacterController.Facing]  # value = <Facing.View: 1>
        __members__: typing.ClassVar[dict[str, CharacterController.Facing]]  # value = {'Movement': <Facing.Movement: 0>, 'View': <Facing.View: 1>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    class Settings:
        """
        Metres, seconds and radians.
        """
        facing: CharacterController.Facing
        def __init__(self) -> None:
            ...
        @property
        def acceleration(self) -> float:
            ...
        @acceleration.setter
        def acceleration(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def air_control(self) -> float:
            ...
        @air_control.setter
        def air_control(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def braking(self) -> float:
            ...
        @braking.setter
        def braking(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def climb_slowdown(self) -> float:
            """
            Share of the speed lost on a stair or a 30 degree slope.
            """
        @climb_slowdown.setter
        def climb_slowdown(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def crouch_speed(self) -> float:
            ...
        @crouch_speed.setter
        def crouch_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def crouched_height(self) -> float:
            ...
        @crouched_height.setter
        def crouched_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def gravity(self) -> float:
            ...
        @gravity.setter
        def gravity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def height(self) -> float:
            ...
        @height.setter
        def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def jump_height(self) -> float:
            ...
        @jump_height.setter
        def jump_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ladder_speed(self) -> float:
            """
            Up and down; half as fast again with `run`.
            """
        @ladder_speed.setter
        def ladder_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def momentum(self) -> float:
            """
            0: speed and direction change at once. 1: a run builds up, takes a few steps to stop and swings wide in a turn.
            """
        @momentum.setter
        def momentum(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def radius(self) -> float:
            ...
        @radius.setter
        def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def run_speed(self) -> float:
            ...
        @run_speed.setter
        def run_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def slope_limit(self) -> float:
            """
            Steeper ground it slides down.
            """
        @slope_limit.setter
        def slope_limit(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def step_height(self) -> float:
            """
            What it walks up without jumping.
            """
        @step_height.setter
        def step_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def turn_speed(self) -> float:
            ...
        @turn_speed.setter
        def turn_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def walk_speed(self) -> float:
            ...
        @walk_speed.setter
        def walk_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    settings: CharacterController.Settings
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, settings: CharacterController.Settings) -> None:
        ...
    def add_collider(self, object: Object3D, recursive: bool = True) -> None:
        """
        Every mesh under `object`, where it is now, becomes ground and walls. The triangles are copied: remove it and add it again after moving it.
        """
    @typing.overload
    def add_ladder(self, ladder: Ladder) -> bool:
        """
        One to climb, where it is now. Walked up to, at its foot or on its landing, the body takes hold of it; then forward is up and back is down, except that what was held to get on goes on the way it went until it is let go. Jumping lets go of the ladder. False if there is no climbing it: too few rungs. It is not a wall for that: see add_collider.
        """
    @typing.overload
    def add_ladder(self, ladder: CharacterController.Climbable) -> bool:
        ...
    def add_vehicle(self, vehicle: DrivenBuggy) -> None:
        """
        One to drive: a BuggyDrive or a BuggyPhysics. With `use` within reach of it, while it stands still, the body walks round to the driver's side and gets in. Then `forward` is the throttle, and back the brakes and after them the reverse gear, `strafe` turns the steering wheel and `jump` is the handbrake. `use` again stops the car and gets out, if there is room to stand beside it. `run` hurries it in and out. Outside, the car is in the body's way.
        """
    def clearance(self, a: Vector3, b: Vector3, margin: typing.SupportsFloat | typing.SupportsIndex = 0.20000000298023224) -> float:
        """
        The closest thing on the way from a to b, as a share of it: for a camera that must not go through walls.
        """
    def motion(self) -> HumanoidAnimator.Motion:
        """
        What HumanoidAnimator.update wants to know.
        """
    def place(self, node: Object3D) -> None:
        """
        Puts a node where the body is.
        """
    def remove_collider(self, object: Object3D) -> None:
        ...
    def remove_ladder(self, ladder: Ladder) -> None:
        ...
    def remove_vehicle(self, vehicle: DrivenBuggy) -> None:
        ...
    def take_wheel(self, vehicle: DrivenBuggy) -> None:
        """
        At its wheel at once, wherever the body is now.
        """
    def teleport(self, position: Vector3, yaw: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Also gets it off a ladder and out of a car.
        """
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex, forward: typing.SupportsFloat | typing.SupportsIndex = 0.0, strafe: typing.SupportsFloat | typing.SupportsIndex = 0.0, run: bool = False, jump: bool = False, crouch: bool = False, view_yaw: typing.SupportsFloat | typing.SupportsIndex = 0.0, use: bool = False) -> None:
        """
        forward and strafe: -1 to 1, along the view and to its left. view_yaw: where the view looks, 0 along +Z. use: into the car within reach, or out of it.
        """
    @property
    def climbing(self) -> bool:
        """
        On a ladder; that counts as grounded.
        """
    @property
    def crouched(self) -> bool:
        ...
    @property
    def driving(self) -> bool:
        """
        At the wheel, where the input goes to the car.
        """
    @property
    def grounded(self) -> bool:
        ...
    @property
    def position(self) -> Vector3:
        """
        Between the feet.
        """
    @property
    def vehicle(self) -> DrivenBuggy | None:
        """
        The car it is in or gets into, or None.
        """
    @property
    def vehicle_in_reach(self) -> DrivenBuggy | None:
        """
        The one that `use` would take it to from here, or None.
        """
    @property
    def velocity(self) -> Vector3:
        ...
    @property
    def yaw(self) -> float:
        ...
class CircleGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, segments: typing.SupportsInt | typing.SupportsIndex = 16, theta_start: typing.SupportsFloat | typing.SupportsIndex = 0.0, theta_length: typing.SupportsFloat | typing.SupportsIndex = 6.2831854820251465) -> None:
        ...
class Clock:
    running: bool
    def __init__(self, auto_start: bool = True) -> None:
        ...
    def get_delta(self) -> float:
        ...
    def get_elapsed_time(self) -> float:
        ...
    def start(self) -> None:
        ...
    def stop(self) -> None:
        ...
    @property
    def elapsed_time(self) -> float:
        ...
    @elapsed_time.setter
    def elapsed_time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Cloth:
    """
    XPBD cloth on the CPU: particles, triangles, pins, sphere/capsule/plane colliders and wind as pressure on each triangle. Works in whatever space its positions are in: gravity, wind, pins and colliders are in that space. Single-threaded and order-fixed, so the same inputs and dt sequence give bit-identical positions. Usually reached through ClothMesh.cloth.
    """
    class Params:
        def __init__(self) -> None:
            ...
        @property
        def air_density(self) -> float:
            """
            kg/m3
            """
        @air_density.setter
        def air_density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def areal_density(self) -> float:
            """
            Mass per area, kg/m2; flag polyester is about 0.1-0.15. Read at construction.
            """
        @areal_density.setter
        def areal_density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def bend_compliance(self) -> float:
            """
            m/N; larger bends more easily.
            """
        @bend_compliance.setter
        def bend_compliance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def collider_slip(self) -> float:
            """
            Tangential velocity kept on contact (1 = no friction).
            """
        @collider_slip.setter
        def collider_slip(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def damping(self) -> float:
            """
            Fraction of velocity lost per second.
            """
        @damping.setter
        def damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def flapping(self) -> float:
            """
            Amplitude of the flapping pressure wave, as a fraction of the dynamic pressure of the flow along the sheet.
            """
        @flapping.setter
        def flapping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def gravity(self) -> Vector3:
            """
            m/s2, in the solver's space
            """
        @gravity.setter
        def gravity(self, arg0: Vector3) -> None:
            ...
        @property
        def gustiness(self) -> float:
            """
            0 = steady wind; 1 = speed +-50 % and direction +-25 degrees, in waves that travel downwind. Applies to set_wind, not to a wind field.
            """
        @gustiness.setter
        def gustiness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def max_step(self) -> float:
            """
            A step() longer than this (s) is clamped, so a hitch does not launch the cloth.
            """
        @max_step.setter
        def max_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def normal_drag(self) -> float:
            """
            Pressure coefficient across the sheet.
            """
        @normal_drag.setter
        def normal_drag(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stretch_compliance(self) -> float:
            """
            m/N; 0 = inextensible as far as the substeps allow.
            """
        @stretch_compliance.setter
        def stretch_compliance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def substeps(self) -> int:
            """
            Substeps per step(); each runs one pass over the constraints.
            """
        @substeps.setter
        def substeps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def tangent_drag(self) -> float:
            """
            Friction coefficient along the sheet.
            """
        @tangent_drag.setter
        def tangent_drag(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def thickness(self) -> float:
            """
            m of padding on every collider.
            """
        @thickness.setter
        def thickness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    def __init__(self, positions: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], indices: typing.Annotated[numpy.typing.ArrayLike, numpy.int64], params: Cloth.Params = ...) -> None:
        """
        positions: (N, 3) float; indices: three per triangle, flat or (M, 3).
        """
    def add_capsule(self, a: Vector3, b: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex) -> int:
        """
        Returns a handle for set_capsule (spheres and capsules share one list).
        """
    def add_plane(self, point: Vector3, normal: Vector3) -> int:
        """
        The cloth stays on the side normal points to. Returns a handle for set_plane.
        """
    def add_sphere(self, center: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex) -> int:
        """
        Returns a handle for set_sphere.
        """
    def bend_constraint_count(self) -> int:
        ...
    def clear_colliders(self) -> None:
        ...
    def is_pinned(self, i: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def particle_count(self) -> int:
        ...
    @typing.overload
    def pin(self, i: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Hold particle i where it is now.
        """
    @typing.overload
    def pin(self, i: typing.SupportsInt | typing.SupportsIndex, target: Vector3) -> None:
        """
        Hold particle i at target; called each frame with a moving target, the particle is carried there over the next step's substeps.
        """
    def pin_many(self, indices: typing.Annotated[numpy.typing.ArrayLike, numpy.int64], targets: typing.Annotated[numpy.typing.ArrayLike, numpy.float32] | None = None) -> None:
        """
        pin(i) or pin(i, target) for many particles in one call: indices a flat integer array, targets None (hold where they are) or an (N, 3) array, one per index. Call it each frame with the targets of a moving hoist.
        """
    def set_capsule(self, handle: typing.SupportsInt | typing.SupportsIndex, a: Vector3, b: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_plane(self, handle: typing.SupportsInt | typing.SupportsIndex, point: Vector3, normal: Vector3) -> None:
        ...
    def set_sphere(self, handle: typing.SupportsInt | typing.SupportsIndex, center: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_wind(self, wind: Vector3) -> None:
        """
        Air velocity, m/s, in the solver's space. The air each triangle feels is this (with params.gustiness) minus the triangle's own velocity.
        """
    def set_wind_field(self, field: collections.abc.Callable[[Vector3, typing.SupportsFloat | typing.SupportsIndex], Vector3]) -> None:
        """
        Replace set_wind (and its gusts) by field(position: Vector3, time: float) -> Vector3, called once per particle per step(), from Python: fine for a few hundred particles, costly beyond. None goes back to set_wind.
        """
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance by dt seconds (clamped to params.max_step).
        """
    def stretch_constraint_count(self) -> int:
        ...
    def triangle_count(self) -> int:
        ...
    def unpin(self, i: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def unpin_many(self, indices: typing.Annotated[numpy.typing.ArrayLike, numpy.int64]) -> None:
        ...
    def wind(self) -> Vector3:
        ...
    @property
    def indices(self) -> numpy.typing.NDArray[numpy.uint32]:
        """
        (M, 3) uint32 copy of the triangles' particle indices.
        """
    @property
    def normals(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N, 3) float32 copy of the area-weighted vertex normals, refreshed by step().
        """
    @property
    def params(self) -> Cloth.Params:
        """
        Live parameters; areal_density only matters at construction.
        """
    @params.setter
    def params(self, arg0: Cloth.Params) -> None:
        ...
    @property
    def pinned(self) -> numpy.typing.NDArray[numpy.bool]:
        """
        (N,) bool: which particles are pinned.
        """
    @property
    def positions(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N, 3) float32 copy of the particle positions.
        """
    @property
    def time(self) -> float:
        """
        Simulated seconds so far.
        """
    @property
    def velocities(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N, 3) float32 copy of the particle velocities, m/s.
        """
class ClothMesh:
    """
    A Cloth bound to a BufferGeometry: vertices that share a position become one particle, and update(dt) steps the cloth and writes positions and normals back. The cloth works in the geometry's own space, so keep the mesh unrotated and unscaled (or give gravity, wind, pins and colliders in its frame).
    """
    def __init__(self, geometry: BufferGeometry, params: Cloth.Params = ..., weld_distance: typing.SupportsFloat | typing.SupportsIndex = 9.999999747378752e-06) -> None:
        ...
    def particle_of(self, vertex: typing.SupportsInt | typing.SupportsIndex) -> int:
        """
        The particle a geometry vertex was welded into.
        """
    @typing.overload
    def particles_where(self, predicate: collections.abc.Callable[[Vector3], bool]) -> numpy.typing.NDArray[numpy.int64]:
        """
        Indices (int64 array) of the particles whose present position satisfies predicate(Vector3) -> bool; called once per particle, so a set-up call, not a per-frame one.
        """
    @typing.overload
    def particles_where(self, x_min: typing.SupportsFloat | typing.SupportsIndex = ..., x_max: typing.SupportsFloat | typing.SupportsIndex = ..., y_min: typing.SupportsFloat | typing.SupportsIndex = ..., y_max: typing.SupportsFloat | typing.SupportsIndex = ..., z_min: typing.SupportsFloat | typing.SupportsIndex = ..., z_max: typing.SupportsFloat | typing.SupportsIndex = ...) -> numpy.typing.NDArray[numpy.int64]:
        """
        Indices (int64 array) of the particles inside a box, bounds inclusive; for pinning an edge or a corner without knowing the vertex layout. For any other predicate, test cloth.positions with numpy.
        """
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Step the cloth by dt and write the geometry.
        """
    def write(self) -> None:
        """
        Write the cloth's positions and normals into the geometry without stepping.
        """
    @property
    def cloth(self) -> Cloth:
        ...
class ColliderBox:
    """
    A box that stands in for a part in collisions, in the frame of the object it belongs to.
    """
    center: Vector3
    rotation: Quaternion
    size: Vector3
    def __init__(self, center: Vector3, size: Vector3, rotation: Quaternion = ..., density: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def density(self) -> float:
        """
        kg/m3 of the box, for a body that moves.
        """
    @density.setter
    def density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Color:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: Color) -> bool:
        ...
    @typing.overload
    def __init__(self) -> None:
        ...
    @typing.overload
    def __init__(self, hex: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, r: typing.SupportsFloat | typing.SupportsIndex, g: typing.SupportsFloat | typing.SupportsIndex, b: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def __init__(self, style: str) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def clone(self) -> Color:
        ...
    def copy(self, color: Color) -> Color:
        ...
    def get_hex(self) -> int:
        ...
    def get_hex_string(self) -> str:
        ...
    def lerp(self, color: Color, alpha: typing.SupportsFloat | typing.SupportsIndex) -> Color:
        ...
    def set_hex(self, hex: typing.SupportsInt | typing.SupportsIndex) -> Color:
        ...
    def set_rgb(self, r: typing.SupportsFloat | typing.SupportsIndex, g: typing.SupportsFloat | typing.SupportsIndex, b: typing.SupportsFloat | typing.SupportsIndex) -> Color:
        ...
    def set_style(self, style: str) -> Color:
        ...
    @property
    def b(self) -> float:
        ...
    @b.setter
    def b(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def g(self) -> float:
        ...
    @g.setter
    def g(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def r(self) -> float:
        ...
    @r.setter
    def r(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ColorKeyframeTrack(KeyframeTrack):
    def __init__(self, name: str, times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], interpolation: Interpolation | None = None) -> None:
        ...
class ColorSpace:
    """
    Members:
    
      NoColorSpace
    
      Linear
    
      SRGB
    """
    Linear: typing.ClassVar[ColorSpace]  # value = <ColorSpace.Linear: 3000>
    NoColorSpace: typing.ClassVar[ColorSpace]  # value = <ColorSpace.NoColorSpace: -1>
    SRGB: typing.ClassVar[ColorSpace]  # value = <ColorSpace.SRGB: 3001>
    __members__: typing.ClassVar[dict[str, ColorSpace]]  # value = {'NoColorSpace': <ColorSpace.NoColorSpace: -1>, 'Linear': <ColorSpace.Linear: 3000>, 'SRGB': <ColorSpace.SRGB: 3001>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class CombineOperation:
    """
    Members:
    
      Multiply
    
      Mix
    
      Add
    """
    Add: typing.ClassVar[CombineOperation]  # value = <CombineOperation.Add: 2>
    Mix: typing.ClassVar[CombineOperation]  # value = <CombineOperation.Mix: 1>
    Multiply: typing.ClassVar[CombineOperation]  # value = <CombineOperation.Multiply: 0>
    __members__: typing.ClassVar[dict[str, CombineOperation]]  # value = {'Multiply': <CombineOperation.Multiply: 0>, 'Mix': <CombineOperation.Mix: 1>, 'Add': <CombineOperation.Add: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ConeGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 1.0, radial_segments: typing.SupportsInt | typing.SupportsIndex = 16, height_segments: typing.SupportsInt | typing.SupportsIndex = 1, open_ended: bool = False, theta_start: typing.SupportsFloat | typing.SupportsIndex = 0.0, theta_length: typing.SupportsFloat | typing.SupportsIndex = 6.2831854820251465) -> None:
        ...
class ContactPoint:
    """
    One manifold point, world space.
    """
    @property
    def impulse(self) -> float:
        """
        Normal impulse magnitude at this point over the substep (N*s).
        """
    @property
    def normal(self) -> Vector3:
        """
        Unit normal pointing INTO the sensor's body.
        """
    @property
    def position(self) -> Vector3:
        ...
class ContactSample:
    """
    One contact reading.
    """
    def __repr__(self) -> str:
        ...
    @property
    def force(self) -> Vector3:
        """
        Mean contact force over the interval (N). Zero while asleep.
        """
    @property
    def in_contact(self) -> bool:
        """
        Latched touch state — stays true while resting, including after the contact pair falls asleep and stops producing points.
        """
    @property
    def observed_points(self) -> int:
        """
        Manifold points seen this interval, before the report cap.
        """
    @property
    def points(self) -> list[ContactPoint]:
        """
        Reported manifold points (capped; see observed_points).
        """
    @property
    def t(self) -> float:
        ...
    @property
    def touch_began(self) -> bool:
        ...
    @property
    def touch_ended(self) -> bool:
        ...
class ContactSensor(Sensor):
    """
    Reports whether the attached body is touching anything, where, and how hard — a bumper, a foot-contact switch, a grasp detector.
    """
    def __init__(self, node: typing.Any, rate_hz: typing.SupportsFloat | typing.SupportsIndex = 0.0, buffer_capacity: typing.SupportsInt | typing.SupportsIndex = 256) -> None:
        """
        Attach to `node`; the rigid body in its ancestry is the one whose contacts are reported.
        """
    def drain(self) -> list[ContactSample]:
        """
        Move all buffered ContactSamples (oldest-first) out as a list; empties the buffer.
        """
    def latest(self) -> ContactSample | None:
        """
        The most recent ContactSample, or None. Survives drain().
        """
    def reset(self) -> None:
        """
        Re-arm: clear the buffer, latch and pending observations.
        """
    @property
    def attached(self) -> bool:
        """
        True while bound to a live rigid body.
        """
    @property
    def available(self) -> int:
        """
        Number of buffered samples.
        """
    @property
    def in_contact(self) -> bool:
        """
        Current latched touch state — the cheap read for a control loop that only wants a foot-down boolean.
        """
    @property
    def rate_hz(self) -> float:
        ...
    @rate_hz.setter
    def rate_hz(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def touch_count(self) -> int:
        """
        How many distinct bodies are currently being touched.
        """
class ConvexGeometry(BufferGeometry):
    def __init__(self, points: collections.abc.Sequence[Vector3]) -> None:
        ...
    def contains_point(self, point: Vector3, tolerance: typing.SupportsFloat | typing.SupportsIndex | None = None) -> bool:
        ...
class ConvexShape:
    """
    A convex solid for IkController to keep clear of: the hull of some points, grown by a radius.
    """
    @staticmethod
    def box(size: Vector3) -> ConvexShape:
        """
        Centred on the origin, with the given length along each axis.
        """
    @staticmethod
    def capsule(start: Vector3, end: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex) -> ConvexShape:
        ...
    @staticmethod
    @typing.overload
    def hull(geometry: BufferGeometry, transform: Matrix4 = ...) -> ConvexShape:
        """
        The hull of a geometry's vertices, moved by `transform` (which may scale).
        """
    @staticmethod
    @typing.overload
    def hull(points: collections.abc.Sequence[typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"]]) -> ConvexShape:
        """
        The hull of any number of points, as N x 3 numbers.
        """
    @staticmethod
    def sphere(radius: typing.SupportsFloat | typing.SupportsIndex) -> ConvexShape:
        ...
    @property
    def radius(self) -> float:
        ...
class Corridors:
    """
    Roads, walkways, forest trails, streams and pole lines across a terrain, and what they do to the land they cross. A road is given as a few points on the map and finds its own level; the ground is graded to it with slopes and no walls, the marks and signs are laid out where roads meet, guardrails stand along the drops, tunnels go through hills, bridges and pipes over streams, and the trees in the way go.
    
        land = tp.Corridors(terrain)
        road = land.add_road([(-150, 20), (-20, -30), (150, 40)])
        land.add_pole_line(land.beside(road, 7, 40))
        land.add_walkway([(-20, -30), (10, 40), (60, 60)])
        land.add_trail([(60, 60), (140, 120)], trees=places)
        land.shape(terrain)
        land.clear(forest)
        scene.add(land.build())
    """
    @typing.overload
    def __init__(self, terrain: Mesh) -> None:
        """
        Over the land as this mesh has it now: a grid of vertices along x and z, as TerrainGenerator makes it.
        """
    @typing.overload
    def __init__(self, height: collections.abc.Callable[[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], float], cell: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Over the land as height(x, z) gives it. cell is how far apart the vertices of a terrain you bring to height_at() yourself are; shape() makes its own fine enough.
        """
    @typing.overload
    def add_crossing(self, road: typing.SupportsInt | typing.SupportsIndex, place: collections.abc.Iterable) -> None:
        """
        A zebra crossing over a road, where it passes nearest to place.
        """
    @typing.overload
    def add_crossing(self, road: typing.SupportsInt | typing.SupportsIndex, place: Vector3) -> None:
        ...
    def add_pole_line(self, points: collections.abc.Iterable, *, height: typing.SupportsFloat | typing.SupportsIndex = 8.0, spacing: typing.SupportsFloat | typing.SupportsIndex = 45.0, wires: typing.SupportsInt | typing.SupportsIndex = 4, sag: typing.SupportsFloat | typing.SupportsIndex = 0.017999999225139618, headroom: typing.SupportsFloat | typing.SupportsIndex = 4.5, clearing: typing.SupportsFloat | typing.SupportsIndex = 4.0, undergrowth: typing.SupportsFloat | typing.SupportsIndex = 2.0) -> int:
        """
        Straight from point to point with a pole at each and as many between as the spacing takes. Trees within clearing metres go, plants lower than undergrowth stay. One wire is a cable on the poles themselves, more hang from crossarms. Returns the line's number.
        """
    def add_road(self, points: collections.abc.Iterable, *, width: typing.SupportsFloat | typing.SupportsIndex = 6.5, shoulder: typing.SupportsFloat | typing.SupportsIndex = 0.800000011920929, gravel: bool = False, one_way: bool = False, wear: typing.SupportsFloat | typing.SupportsIndex = 0.5, junction: Junction = Junction.Auto, corner_radius: typing.SupportsFloat | typing.SupportsIndex = 7.0, max_grade: typing.SupportsFloat | typing.SupportsIndex = 0.09000000357627869, min_radius: typing.SupportsFloat | typing.SupportsIndex = 18.0, crest_radius: typing.SupportsFloat | typing.SupportsIndex = 250.0, cut_angle: typing.SupportsFloat | typing.SupportsIndex = 34.0, fill_angle: typing.SupportsFloat | typing.SupportsIndex = 30.0, clearing: typing.SupportsFloat | typing.SupportsIndex = 3.0, lowest: typing.SupportsFloat | typing.SupportsIndex | None = None, speed_limit: typing.SupportsInt | typing.SupportsIndex = 60, guardrails: bool = True, signs: bool = True) -> int:
        """
        Through the points, (x, z) or (x, y, z) with y not used. Ending on the point it starts from, the road is a circuit; one_way makes a roundabout of that. A road that ends on another gives way to it as junction says, whichever was added first; of two that cross the later one does; and of several that end at one spot the two that go straightest on run through. Add all roads before you ask for anything: they are laid out together, when something first is. Lengths in metres, angles in degrees, max_grade in metres up per metre along; lowest is a height its asphalt stays above, over water. speed_limit, in km/h, decides which drops get a guardrail, which bends a sign and how wide a bend in a tunnel is. Returns the road's number.
        """
    def add_stream(self, points: collections.abc.Iterable, *, width: typing.SupportsFloat | typing.SupportsIndex = 2.0, depth: typing.SupportsFloat | typing.SupportsIndex = 0.3499999940395355, bank: typing.SupportsFloat | typing.SupportsIndex = 0.44999998807907104, bank_angle: typing.SupportsFloat | typing.SupportsIndex = 35.0, wander: typing.SupportsFloat | typing.SupportsIndex = 1.0, flow: typing.SupportsFloat | typing.SupportsIndex = 0.0, stones: typing.SupportsFloat | typing.SupportsIndex = 1.0, clearing: typing.SupportsFloat | typing.SupportsIndex = 0.800000011920929, mouth: typing.SupportsFloat | typing.SupportsIndex | None = None) -> int:
        """
        A stream, from its source on down. It finds the lowest way from each point to the next and digs its own bed there, never uphill: pools and riffles, and runs between stones with a fall now and then where it is steep. What crosses it gets over it: a road on a bridge, or over a pipe where the stream is small, a walkway on a footbridge, a trail on logs. width and depth are of the water as it usually runs, flow in m^3/s (0: what fills such a bed), stones how many lie in it, mouth the level of the lake or the sea it runs out into. river() gives its water. Returns the stream's number.
        """
    def add_trail(self, points: collections.abc.Iterable, *, width: typing.SupportsFloat | typing.SupportsIndex = 0.800000011920929, wander: typing.SupportsFloat | typing.SupportsIndex = 1.0, max_grade: typing.SupportsFloat | typing.SupportsIndex = 0.20000000298023224, clearing: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579, trees: collections.abc.Iterable | None = None, lowest: typing.SupportsFloat | typing.SupportsIndex | None = None) -> int:
        """
        A forest trail, worn into the soil by those who walk there. It finds its own way from each point to the next: along a slope rather than up it, to and fro where it would be steeper than max_grade, and round the trees, whose places are (x, z) or (x, y, z) and whose roots lie across it where they stand close. wander is how much it winds besides; 0 takes it evenly through the points, whatever is there. width is of what is worn bare, about. Given on a road, a walkway or another trail it begins or ends there, else it is lost in the wood. lowest keeps it above a lake or the sea. Returns the trail's number, counted apart from the roads'.
        """
    def add_tunnel(self, road: typing.SupportsInt | typing.SupportsIndex, start: typing.Any, end: typing.Any, *, headroom: typing.SupportsFloat | typing.SupportsIndex = 4.599999904632568, verge: typing.SupportsFloat | typing.SupportsIndex = 1.0, concrete: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, wet: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, lamp_spacing: typing.SupportsFloat | typing.SupportsIndex = 15.0, lamp_color: Color = ..., lamp_intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, seed: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        """
        Take a road through the hill between two places near it, on a circuit the one the road comes to first as start. Best give the foot of the hill on this side and on that: up to there the road follows the ground, it opens where the hill first covers it, and only shape() opens a terrain there. The road goes through as the Norwegian rules for tunnels want it, straight or in one even bend, wide enough for its speed_limit, from well before the one opening to well behind the other, and no steeper than 5 percent. Points that would have it wind there only say about where it goes. Another road can pass over the hill and meets this one no more. headroom is free out to the road's edges, verge goes from there to the wall, concrete is how much of the rock is sprayed and wet how much water comes through, 0 to 1; lamp_spacing 0 leaves out the lamps. VulkanRenderer lights the tunnel from its lamps, for GLRenderer add Tunnel.create_lights(). ValueError when the roads are laid out, if the hill is too low, the road turns too much for one such bend or another one meets it in the tunnel.
        """
    def add_walkway(self, points: collections.abc.Iterable, *, width: typing.SupportsFloat | typing.SupportsIndex = 3.0, gravel: bool = False, crossings: bool = True, max_grade: typing.SupportsFloat | typing.SupportsIndex = 0.0833333358168602, min_radius: typing.SupportsFloat | typing.SupportsIndex = 8.0, side_angle: typing.SupportsFloat | typing.SupportsIndex = 33.70000076293945, clearing: typing.SupportsFloat | typing.SupportsIndex = 1.0, lowest: typing.SupportsFloat | typing.SupportsIndex | None = None) -> int:
        """
        A narrow road for those on foot, asphalt or, with gravel, stone dust. It gives way to every road, whichever was added first, and with crossings there is a zebra crossing where it goes over a road with asphalt and a limit of 50 km/h or less. The measures are those of the Norwegian guide for walkways: 2.5 to 4 m wide, no steeper than 1:12, or 1:20 for a wheelchair. Returns its number, which is one among the roads': beside() finds places for its lamps, centreline() its middle.
        """
    def beside(self, road: typing.SupportsInt | typing.SupportsIndex, offset: typing.SupportsFloat | typing.SupportsIndex, spacing: typing.SupportsFloat | typing.SupportsIndex) -> list[Vector3]:
        """
        Places along a road, offset metres to the right of its middle (below 0: to the left) and spacing apart.
        """
    @typing.overload
    def blocks(self, x: numpy.ndarray, z: numpy.ndarray, height: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.bool]:
        """
        Whether a plant height metres tall cannot stand here; arrays give an array. It cannot on a road or a trail or in a stream, nor, unless it is low, in a cleared strip, inside a roundabout or on ground that was dug away or filled.
        """
    @typing.overload
    def blocks(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex) -> bool:
        ...
    def build(self) -> Group:
        """
        The roads with their rails and signs, the trails, the tunnels (each a Tunnel), the poles and the wires.
        """
    def centreline(self, road: typing.SupportsInt | typing.SupportsIndex) -> list[Vector3]:
        """
        The middle of a road, a point for about every metre, y the height of its surface.
        """
    def clear(self, plants: typing.Any) -> int:
        """
        Take the plants that blocks() says no to out of every InstancedMesh in and under plants, and put the others on the new ground. Trunk and crown at one place go together. For plants on the land as it was: call it once. Returns how many went.
        """
    def guardrails(self) -> list[list[Vector3]]:
        """
        The middle of each guardrail's beam from end to end, a point for about every metre, for the roads as they are now.
        """
    @typing.overload
    def height_at(self, x: numpy.ndarray, z: numpy.ndarray) -> numpy.typing.NDArray[numpy.float32]:
        """
        The ground with the roads, trails and streams in it; arrays give an array. Under these it is a little below the surface.
        """
    @typing.overload
    def height_at(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def paint(self, albedo: typing.Annotated[numpy.typing.ArrayLike, numpy.uint8], world_size: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.uint8]:
        """
        The albedo map with what the work leaves on the ground: gravel along the roads and streams, soil and rock on fresh slopes, trodden earth along the trails. RGBA8 of shape (size, size, 4), as TerrainGenerator.bake_surface_maps gives it.
        """
    def poles(self, line: typing.SupportsInt | typing.SupportsIndex) -> list[Vector3]:
        """
        The feet of a line's poles.
        """
    def river(self, stream: typing.SupportsInt | typing.SupportsIndex, obstacles: collections.abc.Iterable = (), material: Material = None) -> River:
        """
        The water of a stream, running already: add it to the scene and step() it every frame. It goes through the pipes, and round the stones that build() makes and whatever else is given as obstacles. Call it when all roads are there.
        """
    def shape(self, terrain: Mesh) -> None:
        """
        Bring a terrain to the new ground, with its normals and bounds. Where its vertices are too far apart for a road or a trail it gets finer cells along it, in a new geometry. Can be called again after more roads.
        """
    def signs(self) -> list[RoadSign]:
        """
        The signs beside the roads as they are now.
        """
    def stream(self, number: typing.SupportsInt | typing.SupportsIndex) -> list[Vector3]:
        """
        The middle of a stream, a point for about every quarter of a metre, y the water's surface as it usually is.
        """
    def stream_crossings(self) -> list[StreamCrossing]:
        """
        Where roads, walkways and trails go over the streams.
        """
    def trail(self, number: typing.SupportsInt | typing.SupportsIndex) -> list[Vector3]:
        """
        The middle of a trail, a point for about every half metre, y the height of its surface.
        """
    def tunnels(self) -> list[RoadTunnel]:
        """
        The tunnels as they are dug now.
        """
class CrownShape:
    """
    Members:
    
      Sphere
    
      Ellipsoid
    
      Cone
    
      Hemisphere
    
      Cylinder
    
      Ovoid
    """
    Cone: typing.ClassVar[CrownShape]  # value = <CrownShape.Cone: 2>
    Cylinder: typing.ClassVar[CrownShape]  # value = <CrownShape.Cylinder: 4>
    Ellipsoid: typing.ClassVar[CrownShape]  # value = <CrownShape.Ellipsoid: 1>
    Hemisphere: typing.ClassVar[CrownShape]  # value = <CrownShape.Hemisphere: 3>
    Ovoid: typing.ClassVar[CrownShape]  # value = <CrownShape.Ovoid: 5>
    Sphere: typing.ClassVar[CrownShape]  # value = <CrownShape.Sphere: 0>
    __members__: typing.ClassVar[dict[str, CrownShape]]  # value = {'Sphere': <CrownShape.Sphere: 0>, 'Ellipsoid': <CrownShape.Ellipsoid: 1>, 'Cone': <CrownShape.Cone: 2>, 'Hemisphere': <CrownShape.Hemisphere: 3>, 'Cylinder': <CrownShape.Cylinder: 4>, 'Ovoid': <CrownShape.Ovoid: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Curve2:
    def get_length(self) -> float:
        """
        Total arc length, from the cached table.
        """
    def get_lengths(self) -> list[float]:
        """
        Cumulative segment lengths, arc_length_divisions + 1 of them.
        """
    def get_point(self, t: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        """
        Point at curve parameter t in [0, 1] (NOT arc length).
        """
    def get_point_at(self, u: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        """
        Point at fraction u in [0, 1] of the ARC LENGTH — equidistant.
        """
    def get_points(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> list[Vector2]:
        """
        divisions + 1 points, evenly spaced in t.
        """
    def get_points_array(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_points as one (divisions + 1, D) float32 array.
        """
    def get_points_at(self, u: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_point_at for every arc-length fraction in the 1-D array u, as one (len(u), D) float32 array.
        """
    def get_spaced_points(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> list[Vector2]:
        """
        divisions + 1 points, evenly spaced along the curve.
        """
    def get_spaced_points_array(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_spaced_points as one (divisions + 1, D) float32 array.
        """
    def get_tangent(self, t: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        """
        Unit tangent at curve parameter t.
        """
    def get_tangent_at(self, u: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        """
        Unit tangent at fraction u of the arc length.
        """
    def get_tangents_at(self, u: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_tangent_at for every arc-length fraction in the 1-D array u, as one (len(u), D) float32 array.
        """
    def update_arc_lengths(self) -> None:
        """
        Rebuild the arc-length table after editing the curve in place.
        """
    @property
    def arc_length_divisions(self) -> int:
        """
        Segments used to build the arc-length table get_point_at and get_length work from.
        """
    @arc_length_divisions.setter
    def arc_length_divisions(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class Curve3:
    def get_length(self) -> float:
        """
        Total arc length, from the cached table.
        """
    def get_lengths(self) -> list[float]:
        """
        Cumulative segment lengths, arc_length_divisions + 1 of them.
        """
    def get_point(self, t: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        """
        Point at curve parameter t in [0, 1] (NOT arc length).
        """
    def get_point_at(self, u: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        """
        Point at fraction u in [0, 1] of the ARC LENGTH — equidistant.
        """
    def get_points(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> list[Vector3]:
        """
        divisions + 1 points, evenly spaced in t.
        """
    def get_points_array(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_points as one (divisions + 1, D) float32 array.
        """
    def get_points_at(self, u: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_point_at for every arc-length fraction in the 1-D array u, as one (len(u), D) float32 array.
        """
    def get_spaced_points(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> list[Vector3]:
        """
        divisions + 1 points, evenly spaced along the curve.
        """
    def get_spaced_points_array(self, divisions: typing.SupportsInt | typing.SupportsIndex = 5) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_spaced_points as one (divisions + 1, D) float32 array.
        """
    def get_tangent(self, t: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        """
        Unit tangent at curve parameter t.
        """
    def get_tangent_at(self, u: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        """
        Unit tangent at fraction u of the arc length.
        """
    def get_tangents_at(self, u: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        get_tangent_at for every arc-length fraction in the 1-D array u, as one (len(u), D) float32 array.
        """
    def update_arc_lengths(self) -> None:
        """
        Rebuild the arc-length table after editing the curve in place.
        """
    @property
    def arc_length_divisions(self) -> int:
        """
        Segments used to build the arc-length table get_point_at and get_length work from.
        """
    @arc_length_divisions.setter
    def arc_length_divisions(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class CylinderGeometry(BufferGeometry):
    def __init__(self, radius_top: typing.SupportsFloat | typing.SupportsIndex = 1.0, radius_bottom: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 1.0, radial_segments: typing.SupportsInt | typing.SupportsIndex = 16, height_segments: typing.SupportsInt | typing.SupportsIndex = 1, open_ended: bool = False, theta_start: typing.SupportsFloat | typing.SupportsIndex = 0.0, theta_length: typing.SupportsFloat | typing.SupportsIndex = 6.2831854820251465) -> None:
        ...
class DecalGeometry(BufferGeometry):
    def __init__(self, mesh: ..., position: Vector3, orientation: Euler, size: Vector3) -> None:
        """
        The part of mesh's surface inside the box at position, turned by orientation (Euler), of size (x, y across, z the projection depth), as world-space triangles with uvs over the box face. Use it with a material that is transparent, depth_write=False and polygon_offset=True (factor about -4): a decal (bullet holes, blood, scorch marks).
        """
class DeformableAttachment:
    """
    Simulation-mesh vertices of a soft body held to points in a world frame (SoftBody.attach_to_world).
    """
    def release(self) -> None:
        """
        Let go. Idempotent.
        """
    def update_pose(self, position: Vector3, rotation: Quaternion = ...) -> None:
        """
        Move the frame the held points were given in (world space, identity at creation): the held vertices follow.
        """
    @property
    def count(self) -> int:
        """
        How many vertices it holds.
        """
    @property
    def released(self) -> bool:
        ...
class DepthPacking:
    """
    Members:
    
      Basic
    
      RGBA
    """
    Basic: typing.ClassVar[DepthPacking]  # value = <DepthPacking.Basic: 3200>
    RGBA: typing.ClassVar[DepthPacking]  # value = <DepthPacking.RGBA: 3201>
    __members__: typing.ClassVar[dict[str, DepthPacking]]  # value = {'Basic': <DepthPacking.Basic: 3200>, 'RGBA': <DepthPacking.RGBA: 3201>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class DepthSensor(Object3D, Sensor):
    """
    GPU depth sensor: scans the scene from its own pose and returns a world-space point cloud.
    
    Beam convention: beams are cast down the sensor's LOCAL -Z axis (camera convention), and look_at() honours it -- look_at(target) turns the beams toward the target, exactly as it would for a camera. (Older releases gave the sensor the plain-Object3D convention instead, turning local +Z toward the target -- beams aimed exactly backwards, every scan an empty (0, 3) cloud -- and callers compensated by aiming at the mirror point 2*position - target. Such call sites now aim backwards: pass the target itself.)
    """
    def __init__(self, fov_y: typing.SupportsFloat | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex, near: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612, far: typing.SupportsFloat | typing.SupportsIndex = 100.0) -> None:
        """
        Depth sensor with a vertical FOV (deg), output resolution, and the near/far RANGE bounds (m) it reports in -- a blind sphere of radius near out to a max range of far, inclusive at both ends and identical on GL and Vulkan. These are ranges, not view-space clip planes: an off-axis surface is judged by its distance, not by its depth along the view axis.
        """
    def reset_noise(self) -> None:
        """
        Re-seed the noise stream from noise.seed and clear last_scan_time — call between episodes so two runs with the same seed produce the same clouds.
        """
    def scan(self, renderer: typing.Any, scene: Scene) -> numpy.typing.NDArray[numpy.float32]:
        """
        Depth scan -> (N,3) float32 world-space hit points (N = points that hit within far). Works with a GLRenderer (raster depth) or a VulkanRenderer (path-traced through the renderer's acceleration structure -- render() the scene at least once first). Beams go down the sensor's local -Z; aim them with look_at(target) (see the class docstring).
        """
    def scan_begin(self, renderer: typing.Any, scene: Scene) -> bool:
        """
        Fire a scan without waiting for it. Call it AFTER render() on the frame you want sampled: the beams snapshot the sensor's pose (and stamp last_scan_time) here, not at scan_collect. Take delivery with scan_collect on a later frame — on Vulkan a collect with at least one intervening render() is essentially free, whereas scan() blocks on the readback and so pays for every frame already queued behind the fence.
        
            if sensor.scan_due and not sensor.scan_pending:
                sensor.scan_begin(renderer, scene)
            if sensor.scan_ready(renderer):
                pts = sensor.scan_collect(renderer)
        
        Returns True when the cloud is ALREADY complete — the raster (GLRenderer) path has nothing to pipeline, so it does the whole scan here. On Vulkan it returns False and the cloud arrives at a later scan_collect. Either way scan_collect is what hands the points over, so the loop above is correct on both backends; only the frame the cloud lands on differs.
        """
    def scan_collect(self, renderer: typing.Any) -> numpy.typing.NDArray[numpy.float32]:
        """
        Take delivery of a scan_begin -> (N,3) float32 world-space hit points, exactly like scan(). Returns an EMPTY (0,3) array when there was nothing to deliver: no scan outstanding, or a scan_begin the backend refused because too many traces were already in flight. Check scan_ready first (or accept the empty array as 'not yet').
        """
    def scan_ready(self, renderer: typing.Any) -> bool:
        """
        True when a fired scan can be collected without waiting. A poll, never a wait. False when no scan is outstanding. Raster: True as soon as scan_begin has run.
        """
    def scan_rgbd(self, renderer: typing.Any, scene: Scene) -> tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.float32]]:
        """
        RGB-D scan -> (points (N,3) float32 world-space, colors (N,3) float32 in [0,1]). On GL the colors are sampled sRGB; on Vulkan they are LIDAR intensity as greyscale.
        """
    @property
    def far(self) -> float:
        ...
    @property
    def fov(self) -> float:
        ...
    @property
    def height(self) -> int:
        ...
    @property
    def last_scan_time(self) -> float:
        """
        Sim time (s) stamped on the most recent scan — the timestamp to record alongside the cloud. Register the sensor with a PhysxWorld or drive `sim_time` yourself; see threepp.Sensor.
        """
    @property
    def near(self) -> float:
        ...
    @property
    def noise(self) -> RangeNoiseModel:
        """
        The full RangeNoiseModel (stddev, stddev_per_metre, bias, seed). Set `seed` to make a captured dataset replayable; the stream re-seeds on the next scan when the seed changes.
        """
    @noise.setter
    def noise(self, arg0: RangeNoiseModel) -> None:
        ...
    @property
    def range_noise(self) -> float:
        """
        Gaussian range-noise std-dev in metres (0 = perfect sensor). Shorthand for noise.stddev.
        """
    @range_noise.setter
    def range_noise(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def scan_due(self) -> bool:
        """
        True when the rate gate says a scan is due (always true unless rate_hz is set and the sensor is registered with a PhysxWorld).
        """
    @property
    def scan_pending(self) -> bool:
        """
        True between scan_begin and its scan_collect. Firing again while one is outstanding throws the earlier scan away, so a driver on a rate gate should skip a due scan while this is True.
        """
    @property
    def width(self) -> int:
        ...
class DirectionalLight(Light):
    def __init__(self, color: Color = ..., intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def get_target(self) -> Object3D:
        ...
    def set_shadow_bias(self, bias: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def set_shadow_frustum(self, left: typing.SupportsFloat | typing.SupportsIndex = -10.0, right: typing.SupportsFloat | typing.SupportsIndex = 10.0, top: typing.SupportsFloat | typing.SupportsIndex = 10.0, bottom: typing.SupportsFloat | typing.SupportsIndex = -10.0) -> None:
        """
        Resize the directional-light shadow ortho frustum. Call after creation; default ±1 clips almost everything.
        """
    def set_target(self, target: Object3D) -> None:
        ...
    @property
    def shadow(self) -> LightShadow:
        """
        The light's LightShadow (bias, radius, intensity, map_size).
        """
class DirectionalLightHelper(Object3D):
    def __init__(self, light: DirectionalLight, size: typing.SupportsFloat | typing.SupportsIndex = 1.0, color: Color | None = None) -> None:
        ...
    def update(self) -> None:
        ...
class DisplacedMesh(Mesh):
    class HullExclusion:
        def set_pose(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex = 0.0, yaw: typing.SupportsFloat | typing.SupportsIndex = 0.0, pitch: typing.SupportsFloat | typing.SupportsIndex = 0.0, roll: typing.SupportsFloat | typing.SupportsIndex = 0.0, half_length: typing.SupportsFloat | typing.SupportsIndex = -1.0, half_beam: typing.SupportsFloat | typing.SupportsIndex = -1.0) -> None:
            """
            One-call per-frame update: world XZ, waterline height, heading (rad, 0 = +Z) and the two plane angles. half_length/half_beam are left alone when negative, so the usual pattern is to set them once and then call set_pose(x, z, y, yaw, pitch, roll) every frame.
            """
        @property
        def bow_power(self) -> float:
            """
            How her bow runs out: half_beam (1 - (z / half_length)^2) ^ bow_power (default 0.6, a full bow; 1 with stern_beam 0 = the two sharp ends of a longship).
            """
        @bow_power.setter
        def bow_power(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center_x(self) -> float:
            """
            World X of the hull's centre (the exclusion origin).
            """
        @center_x.setter
        def center_x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center_y(self) -> float:
            """
            World Y of the hull's DESIGN WATERLINE at (center_x, center_z) — the height the water should meet the hull at, not the deck. 0 (the default) = the ocean rest plane, i.e. the pre-2026-08 behaviour.
            """
        @center_y.setter
        def center_y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center_z(self) -> float:
            ...
        @center_z.setter
        def center_z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def cos_yaw(self) -> float:
            ...
        @cos_yaw.setter
        def cos_yaw(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def flare(self) -> float:
            """
            open: how much wider she is, a side, for each metre over her waterline.
            """
        @flare.setter
        def flare(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def freeboard(self) -> float:
            """
            open: how high her rail is over the waterline amidships (m). No crest beside her stands higher. 0 (the default) = no limit.
            """
        @freeboard.setter
        def freeboard(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def half_beam(self) -> float:
            """
            Half the beam (m).
            """
        @half_beam.setter
        def half_beam(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def half_length(self) -> float:
            """
            Half the vessel's length (m). 0 DISABLES hull exclusion.
            """
        @half_length.setter
        def half_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def open(self) -> bool:
            """
            An open boat, her inside in sight (default False): the sea comes to her planking as high as it stands, and none of it is over her waterline inside.
            """
        @open.setter
        def open(self, arg0: bool) -> None:
            ...
        @property
        def pitch(self) -> float:
            """
            Waterline-plane pitch (rad), POSITIVE = bow up. Clamped to +/-1 rad.
            """
        @pitch.setter
        def pitch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def roll(self) -> float:
            """
            Waterline-plane roll (rad), POSITIVE = starboard up. Clamped to +/-1 rad.
            """
        @roll.setter
        def roll(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def sin_yaw(self) -> float:
            """
            sin/cos of the heading: forward = (sin_yaw, cos_yaw), starboard = (cos_yaw, -sin_yaw).
            """
        @sin_yaw.setter
        def sin_yaw(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stern_beam(self) -> float:
            """
            The share of her beam the footprint keeps at her stern (default 0.75; about 0.95 for a square transom as wide as she is).
            """
        @stern_beam.setter
        def stern_beam(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class MeshWarp:
        @property
        def center_x(self) -> float:
            ...
        @center_x.setter
        def center_x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center_z(self) -> float:
            ...
        @center_z.setter
        def center_z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def coef_a(self) -> float:
            """
            1 = uniform; lower = denser centre (~0.1 ≈ 10 cm centre / 2.7 m edge).
            """
        @coef_a.setter
        def coef_a(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def half_range(self) -> float:
            """
            Half-extent the warp covers; 0 = uniform grid (disabled).
            """
        @half_range.setter
        def half_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Params:
        @property
        def bound_waves(self) -> bool:
            """
            Second-order bound harmonics (default True): sharper crests, flatter troughs (Longuet-Higgins 1963, Tayfun 1980), exaggerated on steep crests and held at the Stokes limit; none on a cascade given with set_external_cascade. THREEPP_OCEAN_BOUND_WAVES=1/0 overrides it.
            """
        @bound_waves.setter
        def bound_waves(self, arg0: bool) -> None:
            ...
        @property
        def choppiness(self) -> float:
            """
            Horizontal pull of the historical chop, read only with cwm off (the Choppy Wave Model draws choppiness 1); ~0.45 realistic, >=0.8 folds crests.
            """
        @choppiness.setter
        def choppiness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def cwm(self) -> bool:
            """
            Choppy Wave Model (default True): choppiness 1, the first-order Lagrangian surface of Nouguier, Guerin and Chapron 2009, with a per-vertex fold limiter; where a crest is steep it is drawn sharper still (the crest sharpness). False is the historical chop (choppiness). THREEPP_OCEAN_CWM=1/0 overrides it. Live-tunable.
            """
        @cwm.setter
        def cwm(self, arg0: bool) -> None:
            ...
        @property
        def fetch(self) -> float:
            """
            Fetch (m of open water upwind). 0 = fully developed Phillips/PM sea (long swell, peak ~8 V^2/g). Finite = JONSWAP young sea: shorter, steeper waves with more energy at the 10-40 m scale and less swell; 20e3-40e3 reads as a coastal sea. Live-tunable; saturates at ~1600 V^2.
            """
        @fetch.setter
        def fetch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def foam_amount(self) -> float:
            """
            Natural whitecap foam scale, live-tunable (1 = ocean whitewater, 0 = none; the wake field's foam unaffected). Ocean auto-derives ~size/300.
            """
        @foam_amount.setter
        def foam_amount(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def short_wave_spectrum(self) -> bool:
            """
            The measured short-wave spectrum (default False, the Phillips tail alone): adds Elfouhaily et al.'s (1997) wind-dependent short waves, so the sea's slopes reach Cox and Munk's at the wind it is given. Covers the part no texel holds. Read when the renderer first sees the ocean: set it before the first frame. THREEPP_OCEAN_SHORT_WAVE_SPECTRUM=1/0 overrides it.
            """
        @short_wave_spectrum.setter
        def short_wave_spectrum(self, arg0: bool) -> None:
            ...
        @property
        def swell_height(self) -> float:
            """
            Significant height (m) of an optional swell added to the wind sea; 0 = none. Drawn on cascade 0 only: its peak wavelength must lie between tile_size_1 and tile_size_0 / 2 (9.5-17.5 s on a 1 km ocean); outside that it is not drawn and the renderer warns once. Live-tunable.
            """
        @swell_height.setter
        def swell_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def swell_period(self) -> float:
            """
            Swell peak period Tp (s).
            """
        @swell_period.setter
        def swell_period(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def swell_spread(self) -> float:
            """
            Swell spreading s of cos^(2s)(theta/2): ~25 nearby storm, ~75 far away; below 1 is taken as 1.
            """
        @swell_spread.setter
        def swell_spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def swell_theta(self) -> float:
            """
            Direction the swell travels toward (radians, 0 = +X).
            """
        @swell_theta.setter
        def swell_theta(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def texture_size_0(self) -> int:
            """
            Cascade-0 FFT resolution (power of two).
            """
        @texture_size_0.setter
        def texture_size_0(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def texture_size_1(self) -> int:
            """
            Cascade-1 FFT resolution (power of two).
            """
        @texture_size_1.setter
        def texture_size_1(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def texture_size_2(self) -> int:
            """
            Cascade-2 FFT resolution (power of two).
            """
        @texture_size_2.setter
        def texture_size_2(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def tile_size_0(self) -> float:
            """
            Cascade-0 world tile (m); the largest swell wavelength. Must be > 0.
            """
        @tile_size_0.setter
        def tile_size_0(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def tile_size_1(self) -> float:
            """
            Cascade-1 tile (m); 0 disables.
            """
        @tile_size_1.setter
        def tile_size_1(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def tile_size_2(self) -> float:
            """
            Cascade-2 tile (m); 0 disables.
            """
        @tile_size_2.setter
        def tile_size_2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wave_reflections(self) -> bool:
            """
            The water's mirror ray shades the wave it meets as water instead of passing through it to the seabed (default False): no dark slits along steep crests. Live-tunable; THREEPP_OCEAN_WAVE_REFLECTIONS=1/0 overrides it.
            """
        @wave_reflections.setter
        def wave_reflections(self, arg0: bool) -> None:
            ...
        @property
        def wave_scale(self) -> float:
            """
            Global wave-height multiplier; 1.0 = physical.
            """
        @wave_scale.setter
        def wave_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wind_speed(self) -> float:
            """
            Wind speed (m/s); the dominant wave-height lever (Phillips amplitude ~ V^4).
            """
        @wind_speed.setter
        def wind_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wind_theta(self) -> float:
            """
            Direction the wind blows TOWARD (radians, (cos, sin) in world XZ, 0 = toward +X); the waves run that way (the measured Donelan-Hamilton-Hui / Banner spreading).
            """
        @wind_theta.setter
        def wind_theta(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Vessel:
        """
        One vessel on the ocean (mesh.vessel(i)): its hull exclusion. Vessel 0 is the mesh's own hull_exclusion.
        """
        def __repr__(self) -> str:
            ...
        @property
        def hull_exclusion(self) -> DisplacedMesh.HullExclusion:
            """
            This vessel's footprint + waterline plane; set each frame before render(). half_length = 0 (the default) takes the vessel off the ocean.
            """
        @property
        def index(self) -> int:
            ...
    class WakeField:
        """
        The ocean's wake field (mesh.wake_field): world-anchored patches of simulated water surface that carry foam, bubbles under the surface, turbulence, the lane of flattened short waves, and the water's own velocity. Fed by mesh.add_wake_source(), placed with mesh.wake_patch(i). Off until resolution > 0.
        """
        @property
        def aeration_life(self) -> float:
            """
            e-folding time (s) of the bubbles under the surface.
            """
        @aeration_life.setter
        def aeration_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def albedo(self) -> float:
            """
            Scales the light the film and the bubbles turn back; 1 = as the water shade has them (the default). Read every frame. A scene whose camera opens wide at night turns it down: under a moon, or the night sky's own light, a race is otherwise a pale band on a sea that mirrors a dark sky.
            """
        @albedo.setter
        def albedo(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def eddy_texels(self) -> float:
            """
            Size of the large turbulent eddies, in texels, for a patch that does not name its own (WakePatch.eddy).
            """
        @eddy_texels.setter
        def eddy_texels(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def foam_life(self) -> float:
            """
            e-folding time (s) of a thick film of foam.
            """
        @foam_life.setter
        def foam_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def foam_thinning(self) -> float:
            """
            How many times faster a thin film goes than a thick one (>= 1): foam dies from its edges in and breaks up, rather than dimming as a whole.
            """
        @foam_thinning.setter
        def foam_thinning(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lace(self) -> float:
            """
            The foam level (share of the surface covered) that water full of air carries: a race or a boil wears a lace of foam, and its air is drawn in plumes under it. 0 = the film alone over an even haze. Default 0.5. Read every frame.
            """
        @lace.setter
        def lace(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lane_life(self) -> float:
            """
            How long (s) the lane where the short waves are flattened lasts behind a producer 10 m wide (a source of radius 5 m) in a calm; a narrower one's is shorter in proportion, and the wind shortens it and makes it shallower (it grows the short waves back), so a rough sea keeps no mirror astern.
            """
        @lane_life.setter
        def lane_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def patches(self) -> int:
            """
            Patches allocated (1..MAX_WAKE_PATCHES). Latched with resolution.
            """
        @patches.setter
        def patches(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def resolution(self) -> int:
            """
            Texels a side per patch (64..2048); 0 = off, the default. LATCHED when the renderer first sees the mesh: set it before the first render().
            """
        @resolution.setter
        def resolution(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_gain(self) -> float:
            """
            Scales the slope the water shade reads; 1 = what linear theory gives.
            """
        @ripple_gain.setter
        def ripple_gain(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_heights(self) -> bool:
            """
            The ripples' height is part of the ocean's geometry, and an absorbing layer at each window's edge takes up the waves that reach it instead of the forced decay. On by default (THREEPP_WAKE_HEIGHTS=0 turns it off). Live.
            """
        @ripple_heights.setter
        def ripple_heights(self, arg0: bool) -> None:
            ...
        @property
        def ripple_life(self) -> float:
            """
            e-folding time (s) of a ripple. A patch's waves are also made to die before they have crossed it (1.5 x its fastest pusher's speed / its side, a second), because its sea is periodic over its side.
            """
        @ripple_life.setter
        def ripple_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_resolution(self) -> int:
            """
            The patches' RIPPLES, the waves their producers make (a hull's fan, a paddle's rings): wavenumbers a side of each patch's small linear sea, a power of two in 128..1024; 0 = none, the default. Latched with resolution. What forces them is a source's `push`.
            """
        @ripple_resolution.setter
        def ripple_resolution(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_viscosity(self) -> float:
            """
            m2/s: a ripple of wavenumber k also dies at 2 nu k^2, the shortest first.
            """
        @ripple_viscosity.setter
        def ripple_viscosity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def spread(self) -> float:
            """
            Eddy diffusivity K = spread x turbulence x eddy size (m2/s): how fast the lane and the bubbles widen.
            """
        @spread.setter
        def spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def turbulence_life(self) -> float:
            """
            e-folding time (s) of the turbulence.
            """
        @turbulence_life.setter
        def turbulence_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def velocity_life(self) -> float:
            """
            e-folding time (s) of the water's mean flow (a race slowing down).
            """
        @velocity_life.setter
        def velocity_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class WakePatch:
        """
        One patch of the wake field (mesh.wake_patch(i)): a square of water, `size` m a side at the field's resolution, centred where you put it. World-anchored: move the centre every frame (it snaps to whole texels) and what was deposited stays where it was; what the patch leaves behind is dropped. size = 0 turns the patch off and empties it.
        """
        def __repr__(self) -> str:
            ...
        def set(self, center_x: typing.SupportsFloat | typing.SupportsIndex, center_z: typing.SupportsFloat | typing.SupportsIndex, size: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        def set_ripples(self, center_x: typing.SupportsFloat | typing.SupportsIndex, center_z: typing.SupportsFloat | typing.SupportsIndex, size: typing.SupportsFloat | typing.SupportsIndex) -> None:
            """
            Give its ripples their own window (move the centre every frame; a new size starts them from still water).
            """
        @property
        def center_x(self) -> float:
            ...
        @center_x.setter
        def center_x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center_z(self) -> float:
            ...
        @center_z.setter
        def center_z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def eddy(self) -> float:
            """
            Size (m) of the large eddies of this patch's turbulent flow: about the width of what stirs it. 0 = wake_field.eddy_texels texels.
            """
        @eddy.setter
        def eddy(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_center_x(self) -> float:
            ...
        @ripple_center_x.setter
        def ripple_center_x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_center_z(self) -> float:
            ...
        @ripple_center_z.setter
        def ripple_center_z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ripple_size(self) -> float:
            """
            Side (m) of the window its RIPPLES are shown through, which is also the period of its small sea: the smaller, the finer its waves are drawn and the sooner they have to die. 0 = the patch's own window.
            """
        @ripple_size.setter
        def ripple_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def size(self) -> float:
            """
            Side (m). 0 = off.
            """
        @size.setter
        def size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    MAX_VESSELS: typing.ClassVar[int] = 8
    MAX_WAKE_PATCHES: typing.ClassVar[int] = 8
    MAX_WAKE_SOURCES: typing.ClassVar[int] = 256
    def __init__(self, geometry: BufferGeometry, material: typing.Any) -> None:
        """
        Low-level constructor. Most callers want Ocean instead, which builds the plane + water material + cascade defaults for you.
        """
    def add_wake_source(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, vx: typing.SupportsFloat | typing.SupportsIndex = 0.0, vz: typing.SupportsFloat | typing.SupportsIndex = 0.0, radius: typing.SupportsFloat | typing.SupportsIndex = 0.30000001192092896, foam: typing.SupportsFloat | typing.SupportsIndex = 0.0, aeration: typing.SupportsFloat | typing.SupportsIndex = 0.0, turbulence: typing.SupportsFloat | typing.SupportsIndex = 0.0, lane: typing.SupportsFloat | typing.SupportsIndex = 0.0, x_prev: typing.Any = None, z_prev: typing.Any = None, push: typing.SupportsFloat | typing.SupportsIndex = 0.0, ax: typing.SupportsFloat | typing.SupportsIndex = 0.0, az: typing.SupportsFloat | typing.SupportsIndex = 0.0, patch: typing.SupportsInt | typing.SupportsIndex = -1, taper: typing.SupportsFloat | typing.SupportsIndex = 0.0, draft: typing.SupportsFloat | typing.SupportsIndex = 0.0, flux: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        One producer's mark for this frame: a gaussian of `radius` m on the surface, swept from (x_prev, z_prev), where the producer was at the last frame, to (x, z), so a coarse time step leaves no gaps. (vx, vz) is the water velocity it imparts, over the ground (a propeller's race runs astern at its speed THROUGH the water). foam and aeration are 0..1, turbulence is an rms speed in m/s, lane 0..1 is how far the short waves are flattened. It lands in every patch that covers it. More than MAX_WAKE_SOURCES a frame are dropped.
        
        `push` is what forces the RIPPLES (wake_field.ripple_resolution): the force in N the producer bears down on the water with, a gaussian of `radius` drawn out to a line that reaches (ax, az) to either side of (x, z). A floating hull pushes with its weight along its length; where it moves, the waves that keep up with it are the ones that grow, which is its wake. `patch` is the patch whose ripples it forces (-1 = the first that holds it); a source with a push and nothing else leaves only waves. `taper` rounds the line's ends (a trapezoid, the line convolved with one of taper x its half length). `draft` (m) is how deep the load is carried: the push spread over 0..draft, which weakens its waves of wavenumber k by (1 - e^(-k draft)) / (k draft), as a hull's are (0 = a load on the surface).
        
        `flux` is the ripples' other forcing, a hull's THICKNESS: the volume (m3/s) the source puts into the water (negative: a sink), spread like a push (radius, ax/az, taper, draft). A stretch of hull whose sectional area falls by dA toward the way she goes is a source of -U dA at her surge U (thin-ship theory). Moving from (x_prev, z_prev) to (x, z) it presses on the sea with its double-body flow's pressure; unlike a push it leaves no still dent, so the water it raises at a bow is shown with its waves.
        """
    def clear_external_cascade(self, cascade: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Give the cascade back to its spectrum and inverse FFT.
        """
    def clear_wake_sources(self) -> None:
        ...
    def clear_wave_climate(self) -> None:
        """
        Drop the wave climate map: one sea everywhere again.
        """
    def sample_displacements(self, rest_x: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], rest_z: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], cascade_mask: typing.SupportsInt | typing.SupportsIndex = 7) -> numpy.typing.NDArray[numpy.float32]:
        """
        Where the waves have carried the water that lies at rest at each point: an N x 3 float32 array of (dx, height, dz) in metres, so it is now at (rest_x + dx, height, rest_z + dz). sample_heights asks what is at a place; this follows the same water, as the foam on it does. 0 until a Vulkan render() has run.
        """
    def sample_height(self, world_x: typing.SupportsFloat | typing.SupportsIndex, world_z: typing.SupportsFloat | typing.SupportsIndex, cascade_mask: typing.SupportsInt | typing.SupportsIndex = 7) -> float:
        """
        Combined wave height (m) at a world XZ. cascade_mask selects cascades (bit i = cascade i; on GL all of them, whatever the mask). The first call asks for the mirror. On Vulkan it then holds the sea of two frames back, so it returns 0 until the third render() after that call.
        """
    def sample_heights(self, world_x: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], world_z: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], cascade_mask: typing.SupportsInt | typing.SupportsIndex = 7) -> numpy.typing.NDArray[numpy.float32]:
        """
        sample_height at many points in one call: world_x and world_z are 1-D arrays of one length, and the result is a float32 array of the heights (m), each exactly what sample_height returns at its point. The points are shared out over threepp's thread pool, so a hull's or a fleet's points cost one call instead of one each.
        """
    def set_external_cascade(self, cascade: typing.SupportsInt | typing.SupportsIndex, height: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], disp: typing.Any = None) -> None:
        """
        Supply cascade 0, 1 or 2 yourself instead of its spectrum and inverse FFT: `height` is an N x N float32 array in metres (N = the cascade's texture size), row j along z, column i along x, the centre of texel (i, j) over the ocean's XZ at (i + 0.5, j + 0.5) * tile_size / N, periodic over the tile (cascade 1 in its rotated domain); `disp` is the horizontal displacement, N x N x 2 (x, z) in metres, or None for none. The drawn sea is the height times wave_scale and the displacement times the choppiness, as for the built-in waves, but with no bound harmonic (bound_waves) and no crest sharpening of its own, since both read the wavenumber of the spectrum it replaces; displacement, normals, crest foam, the traced surface and sample_height all follow the supplied field. The field is uploaded every frame as it stands, so call this again for each new instant.
        """
    def set_wave_climate(self, map: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], origin_x: typing.SupportsFloat | typing.SupportsIndex, origin_z: typing.SupportsFloat | typing.SupportsIndex, size_x: typing.SupportsFloat | typing.SupportsIndex, size_z: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The site's wave climate: an H x W x 4 float32 map over the rectangle [origin_x, origin_x + size_x] x [origin_z, origin_z + size_z] of the ocean's XZ, row j along z, column i along x, read bilinearly between texel centres and clamped at its edges. Channels 0, 1, 2 scale cascades 0, 1, 2 (height and horizontal displacement, per vertex and per pixel; the crest foam and sample_height follow); channel 3 is not read. 1 everywhere is the sea without a map. Set it before the first render for the crest foam to follow it.
        """
    def shore_bend(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float, float, float, float]:
        """
        The two long cascades' turn over the bed at a rest point, under shore_gain's opt-in: (dx0, dz0, dx1, dz1, amp0, amp1, cos0, sin0, cos1, sin1, dx2, dz2, amp2, cos2, sin2). Cascade c is read at (x + dxc, z + dzc), where the waves that reach (x, z) came from (its crests turned toward the shore and shortened over the bed), its displacement turned by (cosc, sinc); ampc is its refraction factor. Cascade 2, the chop, is bent near the camera only (the shore's near window). (0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0) in the open sea.
        """
    def shore_depth(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        The water's depth under the rest level over the shore's windows (m; 0 on land, -1 outside them), under shore_gain's opt-in.
        """
    def shore_gain(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> tuple[float, float, float]:
        """
        The three cascade gains over the shore's depth at a rest point (Vulkan; read back under sample_height's opt-in, so 1, 1, 1 until sample_height has been called and a frame or two rendered): each cascade shoaled a little and held under the breaking limit over shallow water, the two long ones also spread or gathered by their turn over the bed (lower in a lee, higher on a point), as the drawn sea and sample_height scale them.
        """
    def vessel(self, index: typing.SupportsInt | typing.SupportsIndex) -> DisplacedMesh.Vessel:
        """
        Vessel `index` (0..MAX_VESSELS-1) on this ocean: its own hull_exclusion. Vessel 0 is the mesh's own hull_exclusion. A vessel takes part while its half_length > 0.
        """
    def wake_patch(self, index: typing.SupportsInt | typing.SupportsIndex) -> DisplacedMesh.WakePatch:
        """
        Patch `index` (0..MAX_WAKE_PATCHES-1) of the wake field.
        """
    def wave_climate_gain(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> tuple[float, float, float]:
        """
        The wave climate's three cascade gains at a rest point (1, 1, 1 without a map).
        """
    @property
    def has_wave_climate(self) -> bool:
        ...
    @property
    def hull_exclusion(self) -> DisplacedMesh.HullExclusion:
        """
        Vessel 0's footprint + waterline plane; set each frame before render(). half_length = 0 (the default) disables it. More vessels: vessel(i).
        """
    @property
    def params(self) -> DisplacedMesh.Params:
        ...
    @property
    def rt_proxy_cells(self) -> int:
        """
        The surface the rays see: the acceleration structure is built over every s-th grid line, s chosen so the traced grid has at most this many cells a side (the raster draws the full grid). 0 = trace the full grid. Read when the renderer first sees the mesh. tp.Ocean does not read it: its patch mesh traces a fixed set of triangles.
        """
    @rt_proxy_cells.setter
    def rt_proxy_cells(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def wake_field(self) -> DisplacedMesh.WakeField:
        """
        The wake field's switch and knobs (DisplacedMesh.WakeField).
        """
    @property
    def warp(self) -> DisplacedMesh.MeshWarp:
        ...
class DistanceField:
    """
    The distance to the nearest surface, sampled on a grid and interpolated: typically a hundredth of a cell off, up to half of one at an edge, at a sheet or midway between two surfaces.
    """
    @typing.overload
    def __init__(self, surfaces: SurfaceSet, cell_size: typing.SupportsFloat | typing.SupportsIndex, margin: typing.SupportsFloat | typing.SupportsIndex = 0.25) -> None:
        """
        Over the surfaces and `margin` round them.
        """
    @typing.overload
    def __init__(self, surfaces: SurfaceSet, cell_size: typing.SupportsFloat | typing.SupportsIndex, bounds: Box3) -> None:
        """
        Over `bounds` only. Surfaces outside still count for the distances inside.
        """
    @typing.overload
    def __init__(self, values: ScalarField) -> None:
        """
        From distances worked out elsewhere.
        """
    @typing.overload
    def distance(self, point: Vector3) -> float:
        """
        Interpolated. Outside the grid it is the least it can be when there is nothing out there.
        """
    @typing.overload
    def distance(self, points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        The same for (N,3) points, as N distances.
        """
    @typing.overload
    def gradient(self, point: Vector3) -> Vector3:
        """
        The direction in which the distance grows fastest, about 1 long: the way out.
        """
    @typing.overload
    def gradient(self, points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        The same for (N,3) points, as (N,3) directions.
        """
    @property
    def bounds(self) -> Box3:
        ...
    @property
    def empty(self) -> bool:
        ...
    @property
    def values(self) -> ScalarField:
        """
        The grid itself, a ScalarField. marching_cubes at level d makes the surface d away from everything.
        """
class Downwash:
    """
    Rotor downwash and ring sources for the Vulkan renderer (renderer.downwash = dw). A JET is a rotor's wake: the centre of its rotor plane (world), a thrust (N) and an effective disc radius (m); its strength follows momentum theory, v_i = sqrt(T / (2 rho A)), relative to the reference rotor (an M350: 90 N through a 1 m disc), and fades with the rotor's height over the struck surface (full under 2 m, none from 9 m). RINGS leave a point on the water one after another at a speed (a stone, a fish, a creature surfacing). Up to 8 sources. Readers: a MeshStandardMaterial with ripples > 0 (concentric rings on its normal, a rougher struck disc), every GrassMesh (blades lean out and are pressed down), Renderer-owned ParticleField emitters (a hollow blown under the jet). Host-owned particle fields take the same warp through displace().
    """
    class Kind:
        """
        Members:
        
          Jet
        
          Rings
        """
        Jet: typing.ClassVar[Downwash.Kind]  # value = <Kind.Jet: 1>
        Rings: typing.ClassVar[Downwash.Kind]  # value = <Kind.Rings: 2>
        __members__: typing.ClassVar[dict[str, Downwash.Kind]]  # value = {'Jet': <Kind.Jet: 1>, 'Rings': <Kind.Rings: 2>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    class Source:
        """
        One source; a live reference into its Downwash. Jet fields: center (rotor plane centre), thrust, strength, radius, lobes, lobe_phase, surface_y. Ring fields: center, start_time, speed, spacing, count, amplitude, start_radius, wavelength.
        """
        enabled: bool
        @property
        def amplitude(self) -> float:
            """
            Rings: m, the first ring's height.
            """
        @amplitude.setter
        def amplitude(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center(self) -> Vector3:
            """
            Jet: the centre of the rotor plane, world. Rings: their centre (y unused).
            """
        @center.setter
        def center(self, arg0: Vector3) -> None:
            ...
        @property
        def count(self) -> int:
            """
            Rings: how many.
            """
        @count.setter
        def count(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def kind(self) -> Downwash.Kind:
            ...
        @property
        def lobe_phase(self) -> float:
            """
            Jet: rad.
            """
        @lobe_phase.setter
        def lobe_phase(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lobes(self) -> int:
            """
            Jet: the swell's lobes on the water; 0 = round.
            """
        @lobes.setter
        def lobes(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def radius(self) -> float:
            """
            Jet: effective disc radius, m.
            """
        @radius.setter
        def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def spacing(self) -> float:
            """
            Rings: m between successive rings.
            """
        @spacing.setter
        def spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def speed(self) -> float:
            """
            Rings: m/s outward.
            """
        @speed.setter
        def speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def start_radius(self) -> float:
            """
            Rings: m, where a ring is born.
            """
        @start_radius.setter
        def start_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def start_time(self) -> float:
            """
            Rings: renderer time (sim_time) the first ring leaves.
            """
        @start_time.setter
        def start_time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def strength(self) -> float:
            """
            Jet: >= 0 sets the share directly (1 = the reference rotor) and thrust is unused; negative (default) = from thrust.
            """
        @strength.setter
        def strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def surface_y(self) -> float:
            """
            Jet: the struck surface's height for the particles (and displace()); NaN (default) = each particle's own height. The water and the grass use their own.
            """
        @surface_y.setter
        def surface_y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def thrust(self) -> float:
            """
            Jet: N, all the rotors it stands for.
            """
        @thrust.setter
        def thrust(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wavelength(self) -> float:
            """
            Rings: m, a ring's crest train.
            """
        @wavelength.setter
        def wavelength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    @staticmethod
    def induced_velocity(thrust: typing.SupportsFloat | typing.SupportsIndex, radius: typing.SupportsFloat | typing.SupportsIndex, air_density: typing.SupportsFloat | typing.SupportsIndex = 1.225000023841858) -> float:
        """
        Momentum theory's induced velocity sqrt(T / (2 rho pi R^2)), m/s.
        """
    @staticmethod
    def jet_share(source: Downwash.Source) -> float:
        """
        A jet's share before the height fade (1 = the reference rotor), clamped to [0, 3].
        """
    def __getitem__(self, index: typing.SupportsInt | typing.SupportsIndex) -> Downwash.Source:
        ...
    def __init__(self) -> None:
        ...
    def __len__(self) -> int:
        ...
    def add_jet(self, center: Vector3, thrust: typing.SupportsFloat | typing.SupportsIndex = 90.0, radius: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> Downwash.Source:
        """
        A jet at `center` (the rotor plane's centre); returns its live Source.
        """
    def add_rings(self, center: Vector3, start_time: typing.SupportsFloat | typing.SupportsIndex, speed: typing.SupportsFloat | typing.SupportsIndex = 0.3199999928474426, spacing: typing.SupportsFloat | typing.SupportsIndex = 0.28999999165534973, count: typing.SupportsInt | typing.SupportsIndex = 6, amplitude: typing.SupportsFloat | typing.SupportsIndex = 0.004000000189989805) -> Downwash.Source:
        """
        Rings leaving `center` from `start_time` (renderer time); returns the live Source.
        """
    def clear(self) -> None:
        ...
    def displace(self, points: numpy.typing.NDArray[numpy.float32]) -> None:
        """
        The particle hollow over host-owned positions, in place: an (n, 3) or (n, 4) C-contiguous float32 array of WORLD points (a HostRing field's buffer before submit). The renderer warps only the particles its own emitters integrate; this is the same warp for the rest. Each row's share of the hollow is a hash of its index: keep a particle in its row.
        """
    def remove(self, index: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Removes source `index`; the ones after it move down a place (and so do their references).
        """
    def warp(self, point: Vector3, jitter: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> Vector3:
        """
        The particle hollow on one world point, as the Renderer-owned emitters apply it. `jitter` in [0, 1] is the particle's own share of the hollow's radius (0.45 + 0.55 jitter).
        """
    @property
    def flutter(self) -> float:
        """
        The blades' beat in the jet, a share of the lean.
        """
    @flutter.setter
    def flutter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def hollow_radius(self) -> float:
        """
        m, the hollow the jet blows in a particle cloud at share 1.
        """
    @hollow_radius.setter
    def hollow_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lean_max(self) -> float:
        """
        rad, a blade's lean at the wall jet's peak.
        """
    @lean_max.setter
    def lean_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def press_max(self) -> float:
        """
        Share of a blade's height pressed down under the jet.
        """
    @press_max.setter
    def press_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rim_lift(self) -> float:
        """
        The hollow's rim lifted, a share of its radius.
        """
    @rim_lift.setter
    def rim_lift(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ring_frequency(self) -> float:
        """
        Wavelengths a second the jet's rings travel outward.
        """
    @ring_frequency.setter
    def ring_frequency(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ring_wavelength(self) -> float:
        """
        m, the jet's shortest ring.
        """
    @ring_wavelength.setter
    def ring_wavelength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ring_wavelength_growth(self) -> float:
        """
        m of ring wavelength per m of radius.
        """
    @ring_wavelength_growth.setter
    def ring_wavelength_growth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ripple_amplitude(self) -> float:
        """
        m, the jet's rings at share 1.
        """
    @ripple_amplitude.setter
    def ripple_amplitude(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def roughness_boost(self) -> float:
        """
        Added to the water's roughness in the struck disc.
        """
    @roughness_boost.setter
    def roughness_boost(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class DrivenBuggy:
    """
    A Buggy that drives, whatever it drives on: a BuggyDrive or a BuggyPhysics.
    """
    def place(self, position: Vector3, heading: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Lets the car stand on what is under `position`, with its nose towards +z turned by `heading` radians.
        """
    def recover(self) -> None:
        """
        Back on its wheels, where it is.
        """
    @property
    def car(self) -> Buggy:
        ...
    @property
    def dynamics(self) -> BuggyDynamics:
        """
        Its speed, what its wheels do, and the settings.
        """
    @property
    def heading(self) -> float:
        """
        The way its nose points, around y from +z.
        """
    @property
    def input(self) -> BuggyInput:
        """
        It stays so until it is changed. With a character at the wheel, what the character does.
        """
    @input.setter
    def input(self, arg0: BuggyInput) -> None:
        ...
    @property
    def overturned(self) -> bool:
        """
        Whether it lies on its side or its roof and will not get up by itself.
        """
class EXRLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes, flip_y: bool = True) -> Texture:
        """
        Load an OpenEXR .exr equirectangular environment as a float Texture.
        """
class EffectComposer:
    """
    A chain of full-screen passes (GLRenderer only). Every pass works on linear HDR; the composer tone-maps once at the end through an implicit OutputPass.
    """
    def __init__(self, renderer: GLRenderer, samples: typing.SupportsInt | typing.SupportsIndex = 0, type: str | None = None, depth_buffer: bool = True, stencil_buffer: bool = True) -> None:
        """
        samples: MSAA samples for the internal targets (0 = off). type: 'HalfFloat' (default), 'Float' or 'UnsignedByte' (cheaper, but bands in dark gradients).
        """
    def add_pass(self, pass_: Pass) -> None:
        ...
    def get_pixel_ratio(self) -> float:
        ...
    def insert_pass(self, pass_: Pass, index: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def read_pixels(self, renderer: GLRenderer, flip: bool = True) -> numpy.typing.NDArray[numpy.uint8]:
        """
        The chain's finished image as an (H, W, 3) uint8 array (use with render_to_screen=False; linear HDR clamped unless the chain ends in an OutputPass).
        """
    def remove_pass(self, pass_: Pass) -> None:
        ...
    def render(self, delta_time: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def set_pixel_ratio(self, pixel_ratio: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_size(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Resize the internal targets (framebuffer pixels; the pixel ratio is applied here).
        """
    @property
    def passes(self) -> list[Pass]:
        """
        A fresh list of the passes (editing it does not change the chain).
        """
    @property
    def render_to_screen(self) -> bool:
        """
        False keeps the result offscreen (read it with read_pixels()).
        """
    @render_to_screen.setter
    def render_to_screen(self, arg0: bool) -> None:
        ...
class EglContext:
    @staticmethod
    def available() -> bool:
        """
        True when libEGL loaded and reports at least one device.
        """
    @staticmethod
    def device_count() -> int:
        """
        How many devices eglQueryDevicesEXT reports; 0 if EGL is unusable.
        """
    def __init__(self, width: typing.SupportsInt | typing.SupportsIndex = 1, height: typing.SupportsInt | typing.SupportsIndex = 1, device: typing.SupportsInt | typing.SupportsIndex = -1, require_hardware: bool = True, surfaceless: bool = False) -> None:
        """
        A hardware OpenGL context with no window system: no X server, no Wayland, no display of any kind. This is how a compute node renders.
        
        SIZE IT: with no render target bound the renderer draws into, and reads back from, framebuffer 0 - which here is the pbuffer. width/height must be at least the renderer's size, or readback returns undefined bytes silently. GLRenderer(context, w, h) checks this for you.
        
        require_hardware=True (the default) refuses a context whose renderer is a software rasteriser, because a job that renders on llvmpipe succeeds, looks correct, and wastes the whole GPU allocation.
        
        One context per process: GLAD's function pointers are process-wide.
        """
    def make_current(self) -> None:
        """
        Rebind to the calling thread (and re-bind desktop GL, which is per-thread).
        """
    @property
    def cuda_device_index(self) -> int:
        """
        CUDA ordinal of the bound GPU, or -1. EGL and CUDA device order are different enumerations - on a multi-GPU node this is how a render is matched to the GPU a tensor lives on.
        """
    @property
    def device_index(self) -> int:
        ...
    @property
    def drawable_height(self) -> int:
        ...
    @property
    def drawable_width(self) -> int:
        ...
    @property
    def egl_vendor(self) -> str:
        ...
    @property
    def egl_version(self) -> str:
        ...
    @property
    def hardware_accelerated(self) -> bool:
        ...
    @property
    def platform(self) -> str:
        """
        'device' or 'surfaceless'
        """
    @property
    def renderer(self) -> str:
        """
        GL_RENDERER - e.g. 'NVIDIA H100 80GB HBM3/PCIe/SSE2'
        """
    @property
    def vendor(self) -> str:
        ...
    @property
    def version(self) -> str:
        ...
class ErosionType:
    """
    Members:
    
      Off
    
      Hydraulic
    
      Thermal
    
      Both
    """
    Both: typing.ClassVar[ErosionType]  # value = <ErosionType.Both: 3>
    Hydraulic: typing.ClassVar[ErosionType]  # value = <ErosionType.Hydraulic: 1>
    Off: typing.ClassVar[ErosionType]  # value = <ErosionType.Off: 0>
    Thermal: typing.ClassVar[ErosionType]  # value = <ErosionType.Thermal: 2>
    __members__: typing.ClassVar[dict[str, ErosionType]]  # value = {'Off': <ErosionType.Off: 0>, 'Hydraulic': <ErosionType.Hydraulic: 1>, 'Thermal': <ErosionType.Thermal: 2>, 'Both': <ErosionType.Both: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Euler:
    __hash__: typing.ClassVar[None] = None
    order: RotationOrder
    def __eq__(self, arg0: Euler) -> bool:
        ...
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, y: typing.SupportsFloat | typing.SupportsIndex = 0.0, z: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def set(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> Euler:
        ...
    @property
    def x(self) -> float:
        ...
    @x.setter
    def x(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def y(self) -> float:
        ...
    @y.setter
    def y(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z(self) -> float:
        ...
    @z.setter
    def z(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ExtrudeGeometry(BufferGeometry):
    def __init__(self, shapes: typing.Any, depth: typing.SupportsFloat | typing.SupportsIndex = 1.0, steps: typing.SupportsInt | typing.SupportsIndex = 1, bevel_enabled: bool = True, curve_segments: typing.SupportsInt | typing.SupportsIndex = 12, bevel_thickness: typing.SupportsFloat | typing.SupportsIndex = 0.20000000298023224, bevel_size: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612, bevel_offset: typing.SupportsFloat | typing.SupportsIndex = 0.0, bevel_segments: typing.SupportsInt | typing.SupportsIndex = 3) -> None:
        ...
class FactoryHall(Group):
    """
    A steel-framed industrial hall: columns, roof trusses, cladding, gates, doors, windows, rooflights, lamps and a concrete floor. Its length lies along x and its span along z. Its origin is in the middle of the floor, whose top is y = 0; ground around it belongs a little lower. The lamps and rooflights are emissive surfaces, from which VulkanRenderer with ray tracing lights the hall. For other renderers see create_lights(). The same params give the same hall.
    """
    @staticmethod
    def inner_columns(params: FactoryHallParams) -> list[Vector3]:
        """
        Middles of the columns inside such a hall, on the floor.
        """
    @staticmethod
    def standard_openings(params: FactoryHallParams) -> list[FactoryHallOpening]:
        ...
    def __init__(self, params: FactoryHallParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for the floor, walls, gates, doors, roof, steel and lamps. PhysxWorld.add_factory_hall makes a body of them.
        """
    def create_lights(self, direct: bool = True) -> Group:
        """
        Lights that shine like the lamps and rooflights do now, as a Group in the hall's frame: area lights, and a hemisphere light for what floor and roof throw back. GLRenderer needs them all. VulkanRenderer needs none with ray tracing, and those of direct=False without it. They cast no shadows.
        """
    def set_daylight(self, radiance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_lamp_intensity(self, radiance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inner_length(self) -> float:
        """
        Between the walls' inner faces, along x.
        """
    @property
    def inner_width(self) -> float:
        ...
    @property
    def lamps(self) -> list[Vector3]:
        """
        Middles of the lamps' lower faces, in the hall's frame.
        """
    @property
    def openings(self) -> list[FactoryHallOpening]:
        """
        Those that were built. One that does not fit between the columns is moved to where it does, and left out if it fits nowhere on its side.
        """
    @property
    def outer_length(self) -> float:
        ...
    @property
    def outer_width(self) -> float:
        ...
    @property
    def params(self) -> FactoryHallParams:
        """
        A copy: a hall does not change but for its light.
        """
    @property
    def ridge_height(self) -> float:
        ...
class FactoryHallArea:
    """
    A piece of a FactoryHall's floor.
    """
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: FactoryHallArea) -> bool:
        ...
    def __init__(self, x0: typing.SupportsFloat | typing.SupportsIndex, x1: typing.SupportsFloat | typing.SupportsIndex, z0: typing.SupportsFloat | typing.SupportsIndex, z1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def x0(self) -> float:
        ...
    @x0.setter
    def x0(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def x1(self) -> float:
        ...
    @x1.setter
    def x1(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z0(self) -> float:
        ...
    @z0.setter
    def z0(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z1(self) -> float:
        ...
    @z1.setter
    def z1(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class FactoryHallOpening:
    """
    A hole in a wall of a FactoryHall and what fills it.
    """
    __hash__: typing.ClassVar[None] = None
    kind: FactoryHallOpeningKind
    side: FactoryHallSide
    def __eq__(self, arg0: FactoryHallOpening) -> bool:
        ...
    def __init__(self, kind: FactoryHallOpeningKind, side: FactoryHallSide, at: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 1.0, sill: typing.SupportsFloat | typing.SupportsIndex = 0.0, open: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def at(self) -> float:
        """
        Its middle: x on a long side, z on a gable.
        """
    @at.setter
    def at(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def height(self) -> float:
        ...
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def open(self) -> float:
        """
        Of a gate: 0 shut, 1 all the way up.
        """
    @open.setter
    def open(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sill(self) -> float:
        """
        A window's lower edge over the floor.
        """
    @sill.setter
    def sill(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> float:
        ...
    @width.setter
    def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class FactoryHallOpeningKind:
    """
    Members:
    
      Gate : A sectional overhead gate.
    
      Door : A steel door for people, with an exit sign over it.
    
      Window
    """
    Door: typing.ClassVar[FactoryHallOpeningKind]  # value = <FactoryHallOpeningKind.Door: 1>
    Gate: typing.ClassVar[FactoryHallOpeningKind]  # value = <FactoryHallOpeningKind.Gate: 0>
    Window: typing.ClassVar[FactoryHallOpeningKind]  # value = <FactoryHallOpeningKind.Window: 2>
    __members__: typing.ClassVar[dict[str, FactoryHallOpeningKind]]  # value = {'Gate': <FactoryHallOpeningKind.Gate: 0>, 'Door': <FactoryHallOpeningKind.Door: 1>, 'Window': <FactoryHallOpeningKind.Window: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class FactoryHallParams:
    """
    Lengths in metres.
    """
    door_color: Color
    gate_color: Color
    outside_color: Color
    paint_color: Color
    rooflights: bool
    steel_color: Color
    wall_color: Color
    def __init__(self) -> None:
        ...
    @property
    def aisle_width(self) -> float:
        """
        Of the painted lane between the gables, 0 for none.
        """
    @aisle_width.setter
    def aisle_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bay_length(self) -> float:
        """
        Between the frames, along x.
        """
    @bay_length.setter
    def bay_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bays(self) -> int:
        ...
    @bays.setter
    def bays(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def clear_height(self) -> float:
        """
        Floor to the underside of the trusses.
        """
    @clear_height.setter
    def clear_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def daylight(self) -> float:
        """
        Radiance of the rooflights.
        """
    @daylight.setter
    def daylight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def docks(self) -> int:
        """
        Loading gates in the back wall.
        """
    @docks.setter
    def docks(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def gate_height(self) -> float:
        ...
    @gate_height.setter
    def gate_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gate_open(self) -> float:
        """
        0 shut, 1 all the way up.
        """
    @gate_open.setter
    def gate_open(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gate_width(self) -> float:
        """
        Of the gate in the middle of each gable, 0 for none.
        """
    @gate_width.setter
    def gate_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inner_columns(self) -> list[float]:
        """
        Rows of columns between the long walls, z: one stands under every truss. A copy: assign a list to change it.
        """
    @inner_columns.setter
    def inner_columns(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def lamp_intensity(self) -> float:
        """
        Radiance of the lamps.
        """
    @lamp_intensity.setter
    def lamp_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lamp_rows(self) -> int:
        """
        Along x.
        """
    @lamp_rows.setter
    def lamp_rows(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def lamps_per_bay(self) -> int:
        """
        In each row.
        """
    @lamps_per_bay.setter
    def lamps_per_bay(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def markings(self) -> list[FactoryHallArea]:
        """
        Painted as well. A copy: assign a list to change it.
        """
    @markings.setter
    def markings(self, arg1: collections.abc.Sequence[FactoryHallArea]) -> None:
        ...
    @property
    def openings(self) -> list[FactoryHallOpening]:
        """
        Assign a list: what is read is a copy, and appending to it changes nothing.
        """
    @openings.setter
    def openings(self, arg1: collections.abc.Sequence[FactoryHallOpening]) -> None:
        ...
    @property
    def pits(self) -> list[FactoryHallArea]:
        """
        Holes in the floor, 0.6 m deep. One that reaches the outside of a wall is open there. A copy: assign a list to change it.
        """
    @pits.setter
    def pits(self, arg1: collections.abc.Sequence[FactoryHallArea]) -> None:
        ...
    @property
    def raised(self) -> float:
        """
        The floor's height over the ground outside, which the foundation reaches down to.
        """
    @raised.setter
    def raised(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def roof_pitch(self) -> float:
        """
        Rise per metre.
        """
    @roof_pitch.setter
    def roof_pitch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def span(self) -> float:
        """
        Between the long walls, along z.
        """
    @span.setter
    def span(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def standard(self) -> bool:
        """
        The openings of FactoryHall.standard_openings(), which gate_width to windows steer, or `openings` instead.
        """
    @standard.setter
    def standard(self, arg0: bool) -> None:
        ...
    @property
    def windows(self) -> bool:
        """
        A band of them high up in the long walls.
        """
    @windows.setter
    def windows(self, arg0: bool) -> None:
        ...
class FactoryHallSide:
    """
    A wall of a FactoryHall, by the direction it lies in from the middle.
    
    Members:
    
      Front : +z, a long side.
    
      Back : -z, a long side.
    
      Right : +x, a gable.
    
      Left : -x, a gable.
    """
    Back: typing.ClassVar[FactoryHallSide]  # value = <FactoryHallSide.Back: 1>
    Front: typing.ClassVar[FactoryHallSide]  # value = <FactoryHallSide.Front: 0>
    Left: typing.ClassVar[FactoryHallSide]  # value = <FactoryHallSide.Left: 3>
    Right: typing.ClassVar[FactoryHallSide]  # value = <FactoryHallSide.Right: 2>
    __members__: typing.ClassVar[dict[str, FactoryHallSide]]  # value = {'Front': <FactoryHallSide.Front: 0>, 'Back': <FactoryHallSide.Back: 1>, 'Right': <FactoryHallSide.Right: 2>, 'Left': <FactoryHallSide.Left: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Fence(Group):
    """
    A fence for a garden, a farm or a boundary, with gates to match, along a line on the ground y = 0. SafetyFence is the one for round machines.
    """
    def __init__(self, params: FenceParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for all of it, gates as far open as they are. PhysxWorld.add_collider_boxes makes a body of them.
        """
    def swing(self, gate: typing.SupportsInt | typing.SupportsIndex, open: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Swings `gates[gate]` without building the fence again: 0 shut, 1 all the way. A body made of its colliders does not follow.
        """
    @property
    def gates(self) -> list[FenceGate]:
        """
        The gates as built: each moved to where it fits, without those there is no room for.
        """
    @property
    def params(self) -> FenceParams:
        """
        A copy, with `gates` for its gates.
        """
    @property
    def posts(self) -> list[tuple[float, float]]:
        """
        Where they stand, as (x, z) pairs.
        """
class FenceGate:
    """
    A gate in one side of a Fence, made like the fence beside it. It opens towards the back.
    """
    __hash__: typing.ClassVar[None] = None
    two_leaves: bool
    def __eq__(self, arg0: FenceGate) -> bool:
        ...
    def __init__(self, side: typing.SupportsInt | typing.SupportsIndex = 0, at: typing.SupportsFloat | typing.SupportsIndex = 1.0, width: typing.SupportsFloat | typing.SupportsIndex = 1.0, two_leaves: bool = False, open: typing.SupportsFloat | typing.SupportsIndex = 0.0, flipped: bool = False) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def at(self) -> float:
        """
        Its middle, from that corner.
        """
    @at.setter
    def at(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flipped(self) -> bool:
        """
        A single leaf hung on the side of the later corner.
        """
    @flipped.setter
    def flipped(self, arg0: bool) -> None:
        ...
    @property
    def open(self) -> float:
        """
        0 shut, 1 as far as it goes: 100 degrees, or less if another side or a gate beside it is in the way.
        """
    @open.setter
    def open(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def side(self) -> int:
        """
        From corner `side` of the path to the next one.
        """
    @side.setter
    def side(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> float:
        """
        Clear, between the posts.
        """
    @width.setter
    def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class FenceParams:
    """
    Lengths in metres.
    """
    top: FenceTop
    @staticmethod
    def of(style: FenceStyle) -> FenceParams:
        """
        The usual height, spacing, finish and colour of a style.
        """
    @staticmethod
    def plot(style: FenceStyle, length: typing.SupportsFloat | typing.SupportsIndex, width: typing.SupportsFloat | typing.SupportsIndex) -> FenceParams:
        """
        The same in a closed line round a plot of this size about the origin, its front outside. Side 0 is the one at +z, from -x, and the others follow counterclockwise as seen from above.
        """
    def __init__(self) -> None:
        ...
    @property
    def closed(self) -> bool:
        """
        The last corner joined to the first.
        """
    @closed.setter
    def closed(self, arg0: bool) -> None:
        ...
    @property
    def color(self) -> Color:
        """
        Of the paint, or of the bare wood or zinc.
        """
    @color.setter
    def color(self, arg0: Color) -> None:
        ...
    @property
    def gates(self) -> list[FenceGate]:
        """
        A copy: assign a list to change it.
        """
    @gates.setter
    def gates(self, arg1: collections.abc.Sequence[FenceGate]) -> None:
        ...
    @property
    def height(self) -> float:
        """
        To the top of the pales, boards, rails or net.
        """
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def painted(self) -> bool:
        """
        Or bare wood, or zinc.
        """
    @painted.setter
    def painted(self, arg0: bool) -> None:
        ...
    @property
    def path(self) -> list[tuple[float, float]]:
        """
        The corners as (x, z) pairs. The front, which faces the road, is to the right of the way along them. A copy: assign a list to change it.
        """
    @path.setter
    def path(self, arg1: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        ...
    @property
    def post_spacing(self) -> float:
        """
        At most; a side is divided evenly.
        """
    @post_spacing.setter
    def post_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        """
        Of what differs from board to board.
        """
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def style(self) -> FenceStyle:
        """
        This alone; FenceParams.of sets what goes with it too.
        """
    @style.setter
    def style(self, arg0: FenceStyle) -> None:
        ...
    @property
    def weathering(self) -> float:
        """
        0 new, 1 old.
        """
    @weathering.setter
    def weathering(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class FenceStyle:
    """
    Members:
    
      Picket : Upright pales on two rails, between square posts.
    
      Board : Close boards under a coping, too high to look over.
    
      Ranch : Wide boards along the posts, as round a paddock.
    
      Roundpole : The Norwegian skigard: split poles laid aslant between pairs of stakes, tied with withies.
    
      Iron : Square bars through flat rails.
    
      ChainLink : Netting on steel tubes.
    """
    Board: typing.ClassVar[FenceStyle]  # value = <FenceStyle.Board: 1>
    ChainLink: typing.ClassVar[FenceStyle]  # value = <FenceStyle.ChainLink: 5>
    Iron: typing.ClassVar[FenceStyle]  # value = <FenceStyle.Iron: 4>
    Picket: typing.ClassVar[FenceStyle]  # value = <FenceStyle.Picket: 0>
    Ranch: typing.ClassVar[FenceStyle]  # value = <FenceStyle.Ranch: 2>
    Roundpole: typing.ClassVar[FenceStyle]  # value = <FenceStyle.Roundpole: 3>
    __members__: typing.ClassVar[dict[str, FenceStyle]]  # value = {'Picket': <FenceStyle.Picket: 0>, 'Board': <FenceStyle.Board: 1>, 'Ranch': <FenceStyle.Ranch: 2>, 'Roundpole': <FenceStyle.Roundpole: 3>, 'Iron': <FenceStyle.Iron: 4>, 'ChainLink': <FenceStyle.ChainLink: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class FenceTop:
    """
    How the pales of FenceStyle.Picket and the bars of FenceStyle.Iron end.
    
    Members:
    
      Pointed : Pales in a point, bars in a spear head.
    
      Round : Pales in a half circle, bars in a ball.
    
      Flat
    """
    Flat: typing.ClassVar[FenceTop]  # value = <FenceTop.Flat: 2>
    Pointed: typing.ClassVar[FenceTop]  # value = <FenceTop.Pointed: 0>
    Round: typing.ClassVar[FenceTop]  # value = <FenceTop.Round: 1>
    __members__: typing.ClassVar[dict[str, FenceTop]]  # value = {'Pointed': <FenceTop.Pointed: 0>, 'Round': <FenceTop.Round: 1>, 'Flat': <FenceTop.Flat: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Filter:
    """
    Members:
    
      Nearest
    
      NearestMipmapNearest
    
      NearestMipmapLinear
    
      Linear
    
      LinearMipmapNearest
    
      LinearMipmapLinear
    """
    Linear: typing.ClassVar[Filter]  # value = <Filter.Linear: 1006>
    LinearMipmapLinear: typing.ClassVar[Filter]  # value = <Filter.LinearMipmapLinear: 1008>
    LinearMipmapNearest: typing.ClassVar[Filter]  # value = <Filter.LinearMipmapNearest: 1007>
    Nearest: typing.ClassVar[Filter]  # value = <Filter.Nearest: 1003>
    NearestMipmapLinear: typing.ClassVar[Filter]  # value = <Filter.NearestMipmapLinear: 1005>
    NearestMipmapNearest: typing.ClassVar[Filter]  # value = <Filter.NearestMipmapNearest: 1004>
    __members__: typing.ClassVar[dict[str, Filter]]  # value = {'Nearest': <Filter.Nearest: 1003>, 'NearestMipmapNearest': <Filter.NearestMipmapNearest: 1004>, 'NearestMipmapLinear': <Filter.NearestMipmapLinear: 1005>, 'Linear': <Filter.Linear: 1006>, 'LinearMipmapNearest': <Filter.LinearMipmapNearest: 1007>, 'LinearMipmapLinear': <Filter.LinearMipmapLinear: 1008>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class FixedTendon:
    """
    A joint-space tendon: length is the linear combination sum(c_i * q_i) of the joint positions it spans, so a spring on that length couples those joints. No geometry, so its 'moment arms' are the coefficients — prescribed rather than emergent, which is the trade against SpatialTendon. The joints must be directly connected in the articulation. Build before Articulation.finalize().
    """
    def __init__(self, articulation: Articulation) -> None:
        ...
    def add_joint(self, link: ArticulationLink, coefficient: typing.SupportsFloat | typing.SupportsIndex, recip_coefficient: typing.Any = None, parent: typing.Any = None) -> TendonJoint:
        """
        Bind `link`'s INBOUND joint into the tendon. `coefficient` is c_i in L = sum(c_i q_i) — dimensionally a moment arm for a revolute DOF. `recip_coefficient` scales the response applied back to this DOF; the SDK calls 1/coefficient 'commonly expected', but power balance (F·L̇ = sum(tau_i·q̇_i) with L = sum(c_i q_i)) gives tau_i = F·c_i, so the energetically consistent multiplier is c_i. Defaults to `coefficient` for that reason.
        """
    def open_limits(self) -> None:
        """
        Set limits wide enough never to clamp. The SDK's DEFAULT limit parameters are (+FLT_MAX, -FLT_MAX) — the header itself calls that 'an invalid configuration that can only work if stiffness is zero'. A spring-driven fixed tendon left at the default is a silent no-op: it produces no force at all, and nothing warns.
        """
    def set_limits(self, low: typing.SupportsFloat | typing.SupportsIndex, high: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def damping(self) -> float:
        ...
    @damping.setter
    def damping(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def limit_stiffness(self) -> float:
        ...
    @limit_stiffness.setter
    def limit_stiffness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def limits(self) -> tuple[float, float]:
        ...
    @property
    def num_joints(self) -> int:
        ...
    @property
    def offset(self) -> float:
        ...
    @offset.setter
    def offset(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rest_length(self) -> float:
        ...
    @rest_length.setter
    def rest_length(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stiffness(self) -> float:
        ...
    @stiffness.setter
    def stiffness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Flock(Mesh):
    @typing.overload
    def __init__(self, params: FlockParams) -> None:
        """
        Build a flock from a FlockParams. Add it to a Scene and call update(dt) once per frame.
        """
    @typing.overload
    def __init__(self, bird_count: typing.SupportsInt | typing.SupportsIndex = 18, home: Vector3 = ..., roam_radius: typing.SupportsFloat | typing.SupportsIndex = 42.0, cruise_altitude: typing.SupportsFloat | typing.SupportsIndex = 14.0, cruise_speed: typing.SupportsFloat | typing.SupportsIndex = 9.0, perching: bool = True, seed: typing.SupportsInt | typing.SupportsIndex = 1337) -> None:
        """
        Convenience constructor over the handful of fields most hosts set. For the rest, build a FlockParams and pass that instead.
        """
    def add_perch(self, world_pos: Vector3, world_normal: Vector3, walkable: bool) -> None:
        """
        Add one perch by hand, instead of (or as well as) baking.
        """
    def bake_complete(self) -> bool:
        ...
    def bake_perches(self, scene_root: Object3D) -> None:
        """
        Scan a scene for landable surfaces (async; poll bake_complete()).
        """
    def bake_perches_blocking(self, scene_root: Object3D) -> None:
        """
        Same, but finish before returning.
        """
    def bake_progress(self) -> float:
        ...
    def bird_count(self) -> int:
        ...
    def bird_position(self, i: typing.SupportsInt | typing.SupportsIndex) -> Vector3:
        ...
    def bird_velocity(self, i: typing.SupportsInt | typing.SupportsIndex) -> Vector3:
        ...
    def flying_count(self) -> int:
        ...
    def perch_count(self) -> int:
        ...
    def perched_count(self) -> int:
        ...
    def role_of(self, i: typing.SupportsInt | typing.SupportsIndex) -> BirdRole:
        ...
    def set_disturbance_source(self, source: Object3D) -> None:
        """
        Birds take flight when this object comes within flight_initiation_distance. Pass None to clear.
        """
    def set_observer(self, camera: Camera) -> None:
        """
        Soft repulsion from the camera, so birds do not fly through the lens.
        """
    def set_perch_filter(self, predicate: typing.Any) -> None:
        """
        predicate(mesh) -> bool, deciding which meshes may be landed on (None clears it). Applied by the next bake_perches / bake_perches_blocking.
        """
    def set_wind(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        World XZ wind direction; perched birds turn to face into it.
        """
    def stalled_updates(self) -> int:
        ...
    def startle(self, epicentre: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex = 1000000000.0, strength: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Flush the flock away from a world point.
        """
    def state_of(self, i: typing.SupportsInt | typing.SupportsIndex) -> BirdState:
        ...
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance the simulation and rebake the geometry. CALL ONCE PER FRAME. dt is clamped internally to [0, 0.05] s; dt <= 0 is a no-op.
        """
    def update_count(self) -> int:
        ...
    @property
    def params(self) -> FlockParams:
        """
        A COPY of the construction params (read-only).
        """
class FlockParams:
    birds_cast_shadow: bool
    gait: Gait
    perching: bool
    plumage: BirdPlumage
    shape: BirdShape
    species: BirdSpecies
    @staticmethod
    def herring_gull() -> FlockParams:
        """
        A herring gull's look, size and way of flying. Set the territory and the number after.
        """
    def __init__(self) -> None:
        ...
    @property
    def abort_chance(self) -> float:
        ...
    @abort_chance.setter
    def abort_chance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def altitude_spread(self) -> float:
        ...
    @altitude_spread.setter
    def altitude_spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bird_count(self) -> int:
        """
        Hard-clamped to [0, 256]: neighbour search is O(N^2).
        """
    @bird_count.setter
    def bird_count(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cruise_altitude(self) -> float:
        """
        m above the baked ground under home
        """
    @cruise_altitude.setter
    def cruise_altitude(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cruise_speed(self) -> float:
        ...
    @cruise_speed.setter
    def cruise_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flight_initiation_distance(self) -> float:
        ...
    @flight_initiation_distance.setter
    def flight_initiation_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ground_bias(self) -> float:
        ...
    @ground_bias.setter
    def ground_bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def home(self) -> Vector3:
        """
        Centre of the loiter volume (world m); drifts at runtime.
        """
    @home.setter
    def home(self, arg0: Vector3) -> None:
        ...
    @property
    def home_drift_rate(self) -> float:
        ...
    @home_drift_rate.setter
    def home_drift_rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def launch_contagion(self) -> float:
        ...
    @launch_contagion.setter
    def launch_contagion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leader_fraction(self) -> float:
        ...
    @leader_fraction.setter
    def leader_fraction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lod_far_distance(self) -> float:
        ...
    @lod_far_distance.setter
    def lod_far_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def loner_fraction(self) -> float:
        ...
    @loner_fraction.setter
    def loner_fraction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lookahead_time(self) -> float:
        ...
    @lookahead_time.setter
    def lookahead_time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mass_kg(self) -> float:
        """
        drives wingbeat_hz allometrically
        """
    @mass_kg.setter
    def mass_kg(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_accel_along(self) -> float:
        ...
    @max_accel_along.setter
    def max_accel_along(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_accel_lateral(self) -> float:
        ...
    @max_accel_lateral.setter
    def max_accel_lateral(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_bank(self) -> float:
        ...
    @max_bank.setter
    def max_bank(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_perched_fraction(self) -> float:
        ...
    @max_perched_fraction.setter
    def max_perched_fraction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_speed(self) -> float:
        ...
    @max_speed.setter
    def max_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_turn_rate(self) -> float:
        ...
    @max_turn_rate.setter
    def max_turn_rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_ground_clearance(self) -> float:
        ...
    @min_ground_clearance.setter
    def min_ground_clearance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_speed(self) -> float:
        ...
    @min_speed.setter
    def min_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def neighbour_count(self) -> int:
        """
        Topological, not metric: a fixed NUMBER of nearest neighbours.
        """
    @neighbour_count.setter
    def neighbour_count(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def neighbour_radius(self) -> float:
        ...
    @neighbour_radius.setter
    def neighbour_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def obstacle_margin(self) -> float:
        ...
    @obstacle_margin.setter
    def obstacle_margin(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def perch_contagion(self) -> float:
        ...
    @perch_contagion.setter
    def perch_contagion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def perch_interval_max(self) -> float:
        ...
    @perch_interval_max.setter
    def perch_interval_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def perch_interval_min(self) -> float:
        ...
    @perch_interval_min.setter
    def perch_interval_min(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def perch_search_radius(self) -> float:
        ...
    @perch_search_radius.setter
    def perch_search_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rest_interval_max(self) -> float:
        ...
    @rest_interval_max.setter
    def rest_interval_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rest_interval_min(self) -> float:
        ...
    @rest_interval_min.setter
    def rest_interval_min(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def roam_radius(self) -> float:
        ...
    @roam_radius.setter
    def roam_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def separation_distance(self) -> float:
        ...
    @separation_distance.setter
    def separation_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def size_variation(self) -> float:
        ...
    @size_variation.setter
    def size_variation(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def startle_wave_speed(self) -> float:
        ...
    @startle_wave_speed.setter
    def startle_wave_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_alignment(self) -> float:
        ...
    @w_alignment.setter
    def w_alignment(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_altitude(self) -> float:
        ...
    @w_altitude.setter
    def w_altitude(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_bounds(self) -> float:
        ...
    @w_bounds.setter
    def w_bounds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_cohesion(self) -> float:
        ...
    @w_cohesion.setter
    def w_cohesion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_goal(self) -> float:
        ...
    @w_goal.setter
    def w_goal(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_ground(self) -> float:
        ...
    @w_ground.setter
    def w_ground(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_observer(self) -> float:
        ...
    @w_observer.setter
    def w_observer(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_obstacle(self) -> float:
        ...
    @w_obstacle.setter
    def w_obstacle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_separation(self) -> float:
        ...
    @w_separation.setter
    def w_separation(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def w_wander(self) -> float:
        ...
    @w_wander.setter
    def w_wander(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wind(self) -> Vector2:
        """
        world XZ; perched birds face into it
        """
    @wind.setter
    def wind(self, arg0: Vector2) -> None:
        ...
    @property
    def wingbeat_hz(self) -> float:
        """
        0 => derived from mass_kg
        """
    @wingbeat_hz.setter
    def wingbeat_hz(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Fog:
    color: Color
    def __init__(self, color: Color, near: typing.SupportsFloat | typing.SupportsIndex = 1.0, far: typing.SupportsFloat | typing.SupportsIndex = 1000.0) -> None:
        ...
    @property
    def far(self) -> float:
        ...
    @far.setter
    def far(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def near(self) -> float:
        ...
    @near.setter
    def near(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class FogExp2:
    color: Color
    def __init__(self, color: Color, density: typing.SupportsFloat | typing.SupportsIndex = 0.0002500000118743628) -> None:
        """
        Exponential (Beer-Lambert) participating-media fog. density = σ_t (extinction per metre). On Vulkan this drives full volumetric single-scattering; on GL it falls back to GL_EXP2.
        """
    @property
    def density(self) -> float:
        ...
    @density.setter
    def density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Font:
    def __repr__(self) -> str:
        ...
    def advance(self, text: str, size: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> float:
        """
        Width of `text` at `size`, exactly as Text2D lays it out (widest line).
        """
    def ascender(self, size: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> float:
        """
        Height above the baseline at `size` (positive).
        """
    def descender(self, size: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> float:
        """
        Depth below the baseline at `size` (negative).
        """
    @property
    def family_name(self) -> str:
        ...
class FontLoader:
    def __init__(self) -> None:
        ...
    def default_font(self) -> Font:
        """
        The built-in embedded font (no file needed).
        """
    def load(self, path: os.PathLike | str | bytes) -> typing.Any:
        """
        Load a typeface (.json) or TrueType (.ttf) font; None on failure.
        """
class ForceTorqueSensor(Sensor):
    """
    Load cell on an articulation joint: the wrench the parent link transmits to the child through their joint, as the solver computed it. The input to force control, admittance control and payload estimation.
    """
    @typing.overload
    def __init__(self, node: typing.Any, articulation: ..., link: ..., rate_hz: typing.SupportsFloat | typing.SupportsIndex = 0.0, buffer_capacity: typing.SupportsInt | typing.SupportsIndex = 2048) -> None:
        """
        Measure `link`'s inbound joint. Raises if `link` is the root, or if the articulation has not been finalized.
        """
    @typing.overload
    def __init__(self, node: typing.Any, joint: ..., rate_hz: typing.SupportsFloat | typing.SupportsIndex = 0.0, buffer_capacity: typing.SupportsInt | typing.SupportsIndex = 2048) -> None:
        """
        The same load cell across a plain Joint: the wrench is the solver's constraint force on it, in world axes.
        """
    def drain(self) -> list[WrenchSample]:
        """
        Move all buffered WrenchSamples (oldest-first) out as a list; empties the buffer.
        """
    def drain_array(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Drain all buffered samples as a (N, 7) float64 numpy array with columns [t, fx, fy, fz, tx, ty, tz]. Empties the buffer.
        """
    def latest(self) -> WrenchSample | None:
        """
        The most recent WrenchSample, or None. Survives drain().
        """
    def reset(self) -> None:
        """
        Re-arm: clear the buffer and re-seed the noise.
        """
    @property
    def available(self) -> int:
        """
        Number of buffered samples.
        """
    @property
    def force_noise(self) -> NoiseModel:
        """
        NoiseModel for the force channel (N). Change then call reset().
        """
    @force_noise.setter
    def force_noise(self, arg0: NoiseModel) -> None:
        ...
    @property
    def torque_noise(self) -> NoiseModel:
        """
        NoiseModel for the torque channel (N*m). Change then call reset().
        """
    @torque_noise.setter
    def torque_noise(self, arg0: NoiseModel) -> None:
        ...
class FrameChannel:
    """
    A per-frame image the Vulkan renderer can export for zero-copy CUDA/torch consumption.
    
    Members:
    
      Color
    
      Depth
    
      Normal
    
      Motion
    
      Ids
    
      Albedo
    
      SplatDepth
    """
    Albedo: typing.ClassVar[FrameChannel]  # value = <FrameChannel.Albedo: 5>
    Color: typing.ClassVar[FrameChannel]  # value = <FrameChannel.Color: 0>
    Depth: typing.ClassVar[FrameChannel]  # value = <FrameChannel.Depth: 1>
    Ids: typing.ClassVar[FrameChannel]  # value = <FrameChannel.Ids: 4>
    Motion: typing.ClassVar[FrameChannel]  # value = <FrameChannel.Motion: 3>
    Normal: typing.ClassVar[FrameChannel]  # value = <FrameChannel.Normal: 2>
    SplatDepth: typing.ClassVar[FrameChannel]  # value = <FrameChannel.SplatDepth: 6>
    __members__: typing.ClassVar[dict[str, FrameChannel]]  # value = {'Color': <FrameChannel.Color: 0>, 'Depth': <FrameChannel.Depth: 1>, 'Normal': <FrameChannel.Normal: 2>, 'Motion': <FrameChannel.Motion: 3>, 'Ids': <FrameChannel.Ids: 4>, 'Albedo': <FrameChannel.Albedo: 5>, 'SplatDepth': <FrameChannel.SplatDepth: 6>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GLRenderer:
    auto_clear: bool
    check_shader_errors: bool
    shadow_map_enabled: bool
    sort_objects: bool
    tone_mapping: ToneMapping
    @typing.overload
    def __init__(self, canvas: Canvas) -> None:
        ...
    @typing.overload
    def __init__(self, context: EglContext, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Render with no window, against a hardware EGL context.
        
            ctx = tp.EglContext(1920, 1080)
            renderer = tp.GLRenderer(ctx, 1920, 1080)
        
        Raises ValueError if the context's drawable is smaller than the renderer, which would otherwise corrupt readback silently.
        """
    def clear(self, color: bool = True, depth: bool = True, stencil: bool = True) -> None:
        ...
    def flush_pixels(self, flip: bool = True) -> numpy.typing.NDArray[numpy.uint8] | None:
        """
        The frame a deferred read_pixels() still has queued, or None.
        """
    def gl_buffer_id(self, geometry: BufferGeometry, attribute: str) -> typing.Any:
        ...
    def read_aovs_typed(self, scene: Object3D, camera: Camera, aovs: collections.abc.Sequence[str] = ['rgb', 'instance_ids', 'class_ids']) -> dict:
        """
        Render once and read the picture and its labels: rgb (H, W, 3) uint8, instance_ids and class_ids (H, W) uint32, the top row first. The labels share one extra pass. As VulkanRenderer.read_aovs_typed(), which also has depth, normals, motion and albedo.
        """
    def read_class_ids(self, scene: Object3D, camera: Camera, width: typing.SupportsInt | typing.SupportsIndex = 0, height: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.uint32]:
        """
        Semantic class ids as (H, W) uint32 (0..255; 0 = unset), drawn as read_instance_ids() draws those. Both at once: read_aovs_typed().
        """
    def read_instance_ids(self, scene: Object3D, camera: Camera, width: typing.SupportsInt | typing.SupportsIndex = 0, height: typing.SupportsInt | typing.SupportsIndex = 0) -> numpy.typing.NDArray[numpy.uint32]:
        """
        Per-pixel instance ids as (H, W) uint32, the top row first: the id of the mesh a pixel shows, 0 = sky / nothing there. An object keeps its id across frames; override it with set_instance_id(). Draws the scene once for it, by the objects' own shaders, so cutouts, skinning, wind and clipping are as in the picture, and leaves the picture on screen as it is. Lines, points, sprites, particles and splats have no ids: a pixel of theirs has that of what is behind. The size is the viewport's, seen through the renderer's lens; with width and height it is theirs, a plain pinhole (for a CameraSensor's image, say).
        """
    def read_pixels(self, flip: bool = True, deferred: bool = False) -> numpy.typing.NDArray[numpy.uint8] | None:
        """
        The current framebuffer as an (H, W, 3) uint8 array. deferred=True queues the read and returns the frame the previous deferred call queued (None the first time), so the GPU keeps drawing while Python works on the frame before; flush_pixels() returns the one still queued after the last render.
        """
    def render(self, scene: Object3D, camera: Camera) -> None:
        ...
    def reset_sensor_noise(self) -> None:
        """
        Restart the noise sequence -- call on episode reset so two episodes with the same seed produce the same frames.
        """
    def save_frame(self, path: os.PathLike | str | bytes) -> None:
        ...
    def set_chromatic_aberration(self, enabled: bool = True, red: typing.SupportsFloat | typing.SupportsIndex = 0.0, blue: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Lateral (transverse) chromatic aberration: the red / blue image is magnified about the principal point by (1 + red) / (1 + blue) relative to green; typical lenses sit around +-0.001..0.004. Composes with the lens distortion. Green is untouched (bit-identical). Default off.
        """
    def set_class_id(self, object: Object3D, class_id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Tag an object with a semantic class id (0..255) for read_class_ids(). Objects sharing a class id share a semantic label.
        """
    def set_clear_color(self, color: Color, alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def set_instance_id(self, object: Object3D, instance_id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Give an object an instance id of your choosing, up to 2**31 - 1, in place of the one it gets by itself. Objects given the same id are one instance.
        """
    def set_lens_distortion(self, model: str = 'none', k1: typing.SupportsFloat | typing.SupportsIndex = 0.0, k2: typing.SupportsFloat | typing.SupportsIndex = 0.0, k3: typing.SupportsFloat | typing.SupportsIndex = 0.0, k4: typing.SupportsFloat | typing.SupportsIndex = 0.0, p1: typing.SupportsFloat | typing.SupportsIndex = 0.0, p2: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        OpenCV-compatible lens distortion. 'brown_conrady' takes cv2's (k1, k2, p1, p2, k3); 'fisheye' takes cv2.fisheye's (k1..k4). Applied to renders into the screen (the default framebuffer), as the last step of the frame; render targets are untouched. 'fisheye' on a PerspectiveCamera renders the camera's own pinhole plus up to four side views (as on Vulkan), so the lens sees past 90 degrees off axis at full resolution; each side view in use is one more scene render (1.7x to 2.5x the pixels of a plain frame). Default 'none' (pinhole, zero cost).
        """
    def set_lens_softness(self, enabled: bool = True, sigma: typing.SupportsFloat | typing.SupportsIndex = 0.0010000000474974513) -> None:
        """
        The lens's blur over the whole picture, near and far alike: a Gaussian of standard deviation sigma, a fraction of the image height (0.001 = 1.1 px of 1080), so it looks the same at any resolution. 0.0005 is a sharp lens, 0.001 a small action camera's, 0.002 an old or wet one; at most 0.003. In linear light and before the sensor noise, whose grain stays as fine as the pixels. Default off.
        """
    def set_pixel_ratio(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_scissor(self, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_scissor_test(self, enabled: bool) -> None:
        ...
    def set_sensor_noise(self, enabled: bool = True, full_well: typing.SupportsFloat | typing.SupportsIndex = 20000.0, read_noise: typing.SupportsFloat | typing.SupportsIndex = 3.0, dark_current: typing.SupportsFloat | typing.SupportsIndex = 5.0, prnu_percent: typing.SupportsFloat | typing.SupportsIndex = 0.5, seed: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        """
        Shot/read/dark-current/PRNU sensor noise, in ELECTRONS, applied to the finished frame. GL has no physical camera: the ISO gain is 1 and the dark current integrates over 1/125 s, a default Vulkan renderer's exposure. Deterministic: the same seed replays the same frames, and the same pixels and frame count draw the same numbers as on Vulkan. Default off.
        """
    def set_size(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_viewport(self, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_vignetting(self, enabled: bool = True, natural: typing.SupportsFloat | typing.SupportsIndex = 1.0, mechanical: typing.SupportsFloat | typing.SupportsIndex = 0.0, radius: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Lens vignetting, applied in linear light before the sensor noise (a dimmer corner carries relatively more shot noise, as on a real sensor). natural: 0..1 weight of the cos^4 law (1 = physical); mechanical: 0..1 fraction of the light the lens barrel clips at the farthest corner; radius: 0..1 normalised radius where that loss begins (1 = corner). Moves no pixel. Default off.
        """
    def size(self) -> tuple[int, int]:
        ...
    @property
    def camera_intrinsics(self) -> dict:
        """
        Pinhole intrinsics of the last camera rendered to the screen, in drawing-buffer pixels of the viewport it was rendered into (top-left origin, OpenCV convention), as a dict fx/fy/cx/cy/width/height. Pixel CENTRES are on integers, as in OpenCV and in read_pixels() arrays (array[v][u]): a centred camera has cx = (width - 1) / 2, cy = (height - 1) / 2. COLMAP / nerfstudio / 3D Gaussian splatting count from the pixel EDGE and want cx + 0.5, cy + 0.5. Derived from the camera's own film gauge and focal length -- set a real camera with `cam.film_gauge = 6.3; cam.set_focal_length(4.8)`. Valid after the first render.
        """
    @property
    def chromatic_aberration(self) -> dict:
        """
        Current chromatic-aberration settings as a dict.
        """
    @property
    def env_sun_color(self) -> typing.Annotated[list[float], "FixedSize(3)"]:
        """
        Integrated sun-disc energy (linear RGB irradiance, valid when env_sun_found).
        """
    @property
    def env_sun_direction(self) -> typing.Annotated[list[float], "FixedSize(3)"]:
        """
        Unit direction TOWARD the detected env sun (valid when env_sun_found). Use to align an explicit DirectionalLight with the HDRI.
        """
    @property
    def env_sun_found(self) -> bool:
        """
        True when the current environment has a detected sun disc.
        """
    @property
    def env_sun_policy(self) -> str:
        """
        'auto' (a scene DirectionalLight claims the sun role), 'always', or 'off'.
        """
    @env_sun_policy.setter
    def env_sun_policy(self, arg1: str) -> None:
        ...
    @property
    def lens_distortion(self) -> dict:
        """
        Current lens distortion as a dict (see set_lens_distortion).
        """
    @property
    def lens_overscan(self) -> float:
        """
        Render the scene with the frustum widened by this factor so the lens warp has real geometry for the output corners instead of a clamped, smeared border. Barrel distortion (k1 < 0) and a wide Brown-Conrady lens need it; 1.15-1.3 covers typical wide lenses. Costs effective resolution (the same pixels cover a wider field). camera_intrinsics still reports the OUTPUT camera. Ignored for 'fisheye', which renders side views instead, as on Vulkan. Default 1 (off).
        """
    @lens_overscan.setter
    def lens_overscan(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lens_softness(self) -> dict:
        """
        Current lens-softness settings as a dict.
        """
    @property
    def sensor_noise(self) -> dict:
        """
        Current sensor-noise settings as a dict.
        """
    @property
    def sim_time(self) -> float | None:
        """
        Simulation time in seconds that the renderer's own animated things run by (an Ocean's waves, foam and wakes, wind, particles), or None while they run on the wall clock (the default). Set it each frame before render() for a stepped or filmed scene. None returns to the wall clock; a negative time raises.
        """
    @sim_time.setter
    def sim_time(self, arg1: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    @property
    def tone_mapping_exposure(self) -> float:
        ...
    @tone_mapping_exposure.setter
    def tone_mapping_exposure(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def vignetting(self) -> dict:
        """
        Current vignetting settings as a dict.
        """
class GLTFLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes) -> GLTFResult:
        ...
class GLTFResult:
    def __repr__(self) -> str:
        ...
    def apply_variant(self, name: str, root: Object3D = None) -> None:
        """
        Give every mesh under root (default: scene) its material in the named variant; meshes the variant does not list go back to their load-time material.
        """
    def reset_variants(self, root: Object3D = None) -> None:
        """
        Give every mesh under root (default: scene) its load-time material back.
        """
    def variant_material(self, name: str, mesh: Object3D) -> typing.Any:
        """
        The material this mesh of the result takes in the named variant (without applying it): its variant material, else its load-time one; None for a mesh the variants do not track.
        """
    @property
    def animations(self) -> list[AnimationClip]:
        """
        All AnimationClips in the file.
        """
    @property
    def scene(self) -> Group:
        """
        Root Group of the loaded model.
        """
    @property
    def scenes(self) -> list[Group]:
        """
        All scenes in the file.
        """
    @property
    def variant_names(self) -> list[str]:
        """
        Names of the file's material variants (KHR_materials_variants), in file order; empty if none.
        """
class GTAOPass(Pass):
    """
    Ground-truth ambient occlusion: darkens creases, corners and contact points. Renders the scene once more per frame for normals + depth, then denoises and multiplies the AO in.
    """
    class Output:
        """
        Members:
        
          Off
        
          Default
        
          Diffuse
        
          Depth
        
          Normal
        
          AO
        
          Denoise
        """
        AO: typing.ClassVar[GTAOPass.Output]  # value = <Output.AO: 4>
        Default: typing.ClassVar[GTAOPass.Output]  # value = <Output.Default: 0>
        Denoise: typing.ClassVar[GTAOPass.Output]  # value = <Output.Denoise: 5>
        Depth: typing.ClassVar[GTAOPass.Output]  # value = <Output.Depth: 2>
        Diffuse: typing.ClassVar[GTAOPass.Output]  # value = <Output.Diffuse: 1>
        Normal: typing.ClassVar[GTAOPass.Output]  # value = <Output.Normal: 3>
        Off: typing.ClassVar[GTAOPass.Output]  # value = <Output.Off: -1>
        __members__: typing.ClassVar[dict[str, GTAOPass.Output]]  # value = {'Off': <Output.Off: -1>, 'Default': <Output.Default: 0>, 'Diffuse': <Output.Diffuse: 1>, 'Depth': <Output.Depth: 2>, 'Normal': <Output.Normal: 3>, 'AO': <Output.AO: 4>, 'Denoise': <Output.Denoise: 5>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    def __init__(self, scene: Scene, camera: Camera, width: typing.SupportsInt | typing.SupportsIndex = 512, height: typing.SupportsInt | typing.SupportsIndex = 512) -> None:
        ...
    def set_scene_clip_box(self, box: Box3 | None) -> None:
        """
        Fade AO out beyond `box` (a Box3), so a small scene does not shade a distant backdrop. None removes it.
        """
    def update_gtao_material(self, *, radius: typing.SupportsFloat | typing.SupportsIndex | None = None, distance_exponent: typing.SupportsFloat | typing.SupportsIndex | None = None, thickness: typing.SupportsFloat | typing.SupportsIndex | None = None, distance_fall_off: typing.SupportsFloat | typing.SupportsIndex | None = None, scale: typing.SupportsFloat | typing.SupportsIndex | None = None, samples: typing.SupportsInt | typing.SupportsIndex | None = None, screen_space_radius: bool | None = None) -> None:
        """
        Change the AO estimate; only the keywords given are touched. radius is the world-space reach (0.25), thickness the depth gap beyond which a sample stops occluding (1), scale an exponent on the AO (1), samples the depth taps per pixel (16).
        """
    def update_pd_material(self, *, luma_phi: typing.SupportsFloat | typing.SupportsIndex | None = None, depth_phi: typing.SupportsFloat | typing.SupportsIndex | None = None, normal_phi: typing.SupportsFloat | typing.SupportsIndex | None = None, radius: typing.SupportsFloat | typing.SupportsIndex | None = None, radius_exponent: typing.SupportsFloat | typing.SupportsIndex | None = None, rings: typing.SupportsFloat | typing.SupportsIndex | None = None, samples: typing.SupportsInt | typing.SupportsIndex | None = None) -> None:
        """
        Change the Poisson denoise that follows the AO; only the keywords given are touched.
        """
    @property
    def blend_intensity(self) -> float:
        """
        0 = no AO, 1 = full AO.
        """
    @blend_intensity.setter
    def blend_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def output(self) -> GTAOPass.Output:
        """
        What reaches the next pass: the lit image with AO, or a buffer.
        """
    @output.setter
    def output(self, arg0: GTAOPass.Output) -> None:
        ...
class Gait:
    """
    Members:
    
      Hop
    
      Walk
    """
    Hop: typing.ClassVar[Gait]  # value = <Gait.Hop: 0>
    Walk: typing.ClassVar[Gait]  # value = <Gait.Walk: 1>
    __members__: typing.ClassVar[dict[str, Gait]]  # value = {'Hop': <Gait.Hop: 0>, 'Walk': <Gait.Walk: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GeoScene(Group):
    def __init__(self, pack_dir: str, bands: bool = True, cliff_shell: bool = True, forest: bool = True, forest_extent: typing.SupportsFloat | typing.SupportsIndex = 1100.0, forest_focus: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] = [0.0, 0.0, 0.0], forest_cap: typing.SupportsInt | typing.SupportsIndex = 40000, scatter: bool = True, shell_level_step: typing.SupportsFloat | typing.SupportsIndex = 2.0, shell_extent: typing.SupportsFloat | typing.SupportsIndex = 1200.0, bathymetry: bool = True, shore_slope: typing.SupportsFloat | typing.SupportsIndex = 0.3499999940395355, max_depth: typing.SupportsFloat | typing.SupportsIndex = 180.0, seed: typing.SupportsInt | typing.SupportsIndex = 4242, buildings: bool = True, pitched_roofs: bool = True, measured_roofs: bool = True, urban_props: bool = True, cars: bool = True, boats: bool = True, decks: bool = True, props_cell_size: typing.SupportsFloat | typing.SupportsIndex = 250.0, props_extent: typing.SupportsFloat | typing.SupportsIndex = 1500.0, stream_budget: typing.SupportsInt | typing.SupportsIndex = 2, forest_dilate: typing.SupportsFloat | typing.SupportsIndex = 4.0, urban_forest_cap: typing.SupportsInt | typing.SupportsIndex = 80000, car_max_slope: typing.SupportsFloat | typing.SupportsIndex = 28.0, road_ribbon: bool = True, ribbon_distance: typing.SupportsFloat | typing.SupportsIndex = 600.0, land_use_paint: bool = True, quay_apron: bool = True, stream_prefetch: typing.SupportsFloat | typing.SupportsIndex = 0.0, tile_stage_frames: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        """
        Load a geodata region pack and build the whole terrain scene. Raises RuntimeError if the pack directory is missing or malformed. `car_max_slope` (degrees) refuses a parked car on ground steeper than this: OSM parking polygons are drawn in plan view and some are draped over a mountainside. `road_ribbon` adds bridge decks plus near-field road geometry with crisp edges and lane markings, distance-culled at `ribbon_distance` metres — past that the asphalt painted into the terrain is the road. `land_use_paint` paints the surveyed town surfacing (parking, grass, pitches, quay concrete) into the splat. `quay_apron` raises the reclaimed harbour front out of the water before the bathymetry runs: a Kartverket DTM stores reclaimed land at exactly sea level (93.8% of ground inside the Alesund pack's pier polygons reads 0.00 m), so without it the sink excavates the quay into the seabed and the harbour buildings stand with their walls in the fjord. `stream_prefetch` (metres, default 0 = off) builds and attaches the streamed forest and car cells HIDDEN that far ahead of their ring and shows them when they enter it; the Vulkan renderer admits a hidden mesh over the frames in between, so a cell's first frame on screen only flips it visible. `tile_stage_frames` (default 0 = off) attaches a terrain tile hidden as soon as its bake is done and swaps it in that many updates later, so its swap only flips visibility (the swap comes that many updates later than without).
        """
    def height_at(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        Terrain height (m) at a world XZ — DEM + road carve + relief + bathymetry.
        """
    @typing.overload
    def update(self, pos: Vector3) -> None:
        """
        Once per frame, with the ACTIVE camera position: tile LOD + scatter.
        """
    @typing.overload
    def update(self, pos: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"]) -> None:
        ...
    @typing.overload
    def update(self, pos: Vector3, sensors: collections.abc.Sequence[Vector3]) -> None:
        """
        The same for a scene that sensors read as well as the camera: `sensors` are the world positions of sensor rigs (a sonar under a boat, a lidar on a rover). A terrain tile is as fine as the closest of the camera and the sensors needs; scatter and the streamed forest and cars follow the camera alone. A ray-traced sensor reads the tiles the renderer holds, so without this a sensor far from the camera sees coarse terrain.
        """
    @property
    def attribution(self) -> str:
        ...
    @property
    def height_max(self) -> float:
        ...
    @property
    def height_min(self) -> float:
        ...
    @property
    def pack_world_size(self) -> float:
        ...
    @property
    def sea_level(self) -> float:
        ...
    @property
    def stats(self) -> dict:
        """
        dict: tiles, baking, shell_tris, forest_sites, forest_cells, load_seconds, buildings, building_tris, cars, car_cells_live, boats, deck_runs, cars_rejected_slope, road_chunks, road_chunks_live, apron_cells. `cars` is the pack-wide placement count; `car_cells_live` is what is streamed in around the last update() position. Likewise `road_chunks` is every near-field ribbon chunk built pack-wide and `road_chunks_live` the ones inside ribbon_distance of that position.
        """
    @property
    def stream_stats(self) -> dict:
        """
        dict of the streamed content's cell streamers, 'forest' and 'cars', each a dict: active, cached (cells ever built, kept for revisits), builds / adds (cached cells re-attached) / removes / pending / evictions (CellStreamerOptions::evictRadius) / shows (hidden cells shown) by the last update(), prefetched (cells attached hidden ahead of their ring, stream_prefetch), total_builds, total_removes, total_evictions. All 0 for a layer the pack does not stream.
        """
class GodRaysPass(Pass):
    """
    Sun shafts in hazy air, marched through a DirectionalLight's shadow map: they hold with the sun beside or behind the camera. The light has to cast shadows, and its shadow camera to cover the air that is seen (outside it all air is lit). Goes after the RenderPass. Renders the scene's depth once more per frame. VulkanRenderer has its own: set_height_fog.
    """
    def __init__(self, scene: Scene, camera: Camera, light: DirectionalLight, density: typing.SupportsFloat | typing.SupportsIndex = 0.014999999664723873, intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, max_distance: typing.SupportsFloat | typing.SupportsIndex = 80.0, anisotropy: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579) -> None:
        ...
    @property
    def anisotropy(self) -> float:
        """
        0 scatters evenly; toward 1 the haze glows around the sun.
        """
    @anisotropy.setter
    def anisotropy(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def base_height(self) -> float:
        """
        World height up to which the haze is at its full density.
        """
    @base_height.setter
    def base_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def density(self) -> float:
        """
        Share of light scattered per metre; 0 is clear air.
        """
    @density.setter
    def density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def height_falloff(self) -> float:
        """
        The haze thins to 1/e over this height above base_height; 0 = the same everywhere.
        """
    @height_falloff.setter
    def height_falloff(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def intensity(self) -> float:
        """
        Scale on the light the air sends to the camera.
        """
    @intensity.setter
    def intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_distance(self) -> float:
        """
        How far the view rays are walked.
        """
    @max_distance.setter
    def max_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def steps(self) -> int:
        """
        Steps along a ray.
        """
    @steps.setter
    def steps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class GrassMesh(Mesh):
    wind_dir: Vector2
    def __init__(self, geometry: BufferGeometry, material: typing.Any) -> None:
        ...
    @property
    def blade_height(self) -> float:
        """
        The blades' height (local m) the rotor downwash bends them by (VulkanRenderer.downwash). 0 (default) = estimated from the geometry, the slope of y over heightFrac.
        """
    @blade_height.setter
    def blade_height(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_anim_distance(self) -> float:
        """
        Vulkan: the wind and its BLAS refit freeze once the camera is farther than this (m) from the field's box; the blades hold their pose. 0 (default) = always animate. A field a downwash jet reaches is never frozen.
        """
    @max_anim_distance.setter
    def max_anim_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def time(self) -> float:
        """
        Animation clock (seconds); set per frame to advance the wind.
        """
    @time.setter
    def time(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wind_strength(self) -> float:
        ...
    @wind_strength.setter
    def wind_strength(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class GridHelper(LineSegments):
    def __init__(self, size: typing.SupportsInt | typing.SupportsIndex = 10, divisions: typing.SupportsInt | typing.SupportsIndex = 10, color1: Color = ..., color2: Color = ...) -> None:
        ...
class Group(Object3D):
    def __init__(self) -> None:
        ...
class GuardRail(Group):
    """
    A handrail for a platform or a stairhead, or a steel barrier that stops a truck, along a line on the floor y = 0.
    """
    LADDER_OPENING: typing.ClassVar[float] = 0.800000011920929
    def __init__(self, params: GuardRailParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for all of it, gates as far open as they are. PhysxWorld.add_collider_boxes makes a body of them.
        """
    @property
    def openings(self) -> list[GuardRailOpening]:
        """
        The openings as built: each moved to where it fits between the corners, without those there is no room for.
        """
    @property
    def params(self) -> GuardRailParams:
        """
        A copy, with `openings` for its openings: a rail does not change.
        """
    @property
    def posts(self) -> list[tuple[float, float]]:
        """
        Where they stand, as (x, z) pairs.
        """
class GuardRailKind:
    """
    Members:
    
      Handrail : Round tube, with a rail at half height and a toe board.
    
      Barrier : Ribbed beams between square posts.
    """
    Barrier: typing.ClassVar[GuardRailKind]  # value = <GuardRailKind.Barrier: 1>
    Handrail: typing.ClassVar[GuardRailKind]  # value = <GuardRailKind.Handrail: 0>
    __members__: typing.ClassVar[dict[str, GuardRailKind]]  # value = {'Handrail': <GuardRailKind.Handrail: 0>, 'Barrier': <GuardRailKind.Barrier: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class GuardRailOpening:
    """
    A way through one side of a GuardRail.
    """
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: GuardRailOpening) -> bool:
        ...
    def __init__(self, side: typing.SupportsInt | typing.SupportsIndex = 0, at: typing.SupportsFloat | typing.SupportsIndex = 1.0, width: typing.SupportsFloat | typing.SupportsIndex = 0.8999999761581421, gate: bool = False, open: typing.SupportsFloat | typing.SupportsIndex = 0.0, flipped: bool = False) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def at(self) -> float:
        """
        Its middle, from that corner.
        """
    @at.setter
    def at(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flipped(self) -> bool:
        """
        Hinged on the side of the later corner.
        """
    @flipped.setter
    def flipped(self, arg0: bool) -> None:
        ...
    @property
    def gate(self) -> bool:
        """
        Closed by a swing gate that opens towards the front. Handrails only.
        """
    @gate.setter
    def gate(self, arg0: bool) -> None:
        ...
    @property
    def open(self) -> float:
        """
        Of the gate: 0 shut, 1 all the way.
        """
    @open.setter
    def open(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def side(self) -> int:
        """
        From corner `side` of the path to the next one.
        """
    @side.setter
    def side(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> float:
        """
        Clear, between the posts. GuardRail.LADDER_OPENING leads to a Ladder with handrails.
        """
    @width.setter
    def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class GuardRailParams:
    """
    Lengths in metres.
    """
    color: Color
    kind: GuardRailKind
    @staticmethod
    def barrier(beams: typing.SupportsInt | typing.SupportsIndex = 1) -> GuardRailParams:
        """
        A yellow barrier with one beam, 0.45 m high, or two, 1.1 m high.
        """
    def __init__(self) -> None:
        ...
    @property
    def closed(self) -> bool:
        """
        The last corner joined to the first.
        """
    @closed.setter
    def closed(self, arg0: bool) -> None:
        ...
    @property
    def height(self) -> float:
        """
        Of a handrail's middle, or a barrier's posts.
        """
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def openings(self) -> list[GuardRailOpening]:
        """
        A copy: assign a list to change it.
        """
    @openings.setter
    def openings(self, arg1: collections.abc.Sequence[GuardRailOpening]) -> None:
        ...
    @property
    def painted(self) -> bool:
        """
        Or zinc.
        """
    @painted.setter
    def painted(self, arg0: bool) -> None:
        ...
    @property
    def path(self) -> list[tuple[float, float]]:
        """
        The corners as (x, z) pairs. The front, where people walk, is to the right of the way along them. A copy: assign a list to change it.
        """
    @path.setter
    def path(self, arg1: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        ...
    @property
    def spacing(self) -> float:
        """
        From post to post at most.
        """
    @spacing.setter
    def spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def toe_board(self) -> bool:
        """
        Of a handrail.
        """
    @toe_board.setter
    def toe_board(self, arg0: bool) -> None:
        ...
class HemisphereLight(Light):
    ground_color: Color
    def __init__(self, sky_color: Color = ..., ground_color: Color = ..., intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
class HemisphereLightHelper(Object3D):
    color: Color | None
    def __init__(self, light: HemisphereLight, size: typing.SupportsFloat | typing.SupportsIndex = 1.0, color: Color | None = None) -> None:
        ...
    def update(self) -> None:
        ...
class HorizontalAlignment:
    """
    Members:
    
      Left
    
      Center
    
      Right
    """
    Center: typing.ClassVar[HorizontalAlignment]  # value = <HorizontalAlignment.Center: 1>
    Left: typing.ClassVar[HorizontalAlignment]  # value = <HorizontalAlignment.Left: 0>
    Right: typing.ClassVar[HorizontalAlignment]  # value = <HorizontalAlignment.Right: 2>
    __members__: typing.ClassVar[dict[str, HorizontalAlignment]]  # value = {'Left': <HorizontalAlignment.Left: 0>, 'Center': <HorizontalAlignment.Center: 1>, 'Right': <HorizontalAlignment.Right: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class HumanoidAnimator:
    """
    Walks, runs and stands a humanoid model from nothing but where it is going. There are no clips: every foothold is planned from the velocity and looked up on the ground.
    """
    class Foot:
        @property
        def pitch(self) -> float:
            """
            Toes up, radians.
            """
        @property
        def planted(self) -> bool:
            ...
        @property
        def position(self) -> Vector3:
            """
            On the sole, under the ankle.
            """
    class Motion:
        """
        What the body does this frame, in world space.
        """
        class Ahead:
            position: Vector3
            def __init__(self, time: typing.SupportsFloat | typing.SupportsIndex, position: Vector3, yaw: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def time(self) -> float:
                ...
            @time.setter
            def time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def yaw(self) -> float:
                ...
            @yaw.setter
            def yaw(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        grounded: bool
        velocity: Vector3
        def __init__(self, position: Vector3, yaw: typing.SupportsFloat | typing.SupportsIndex = 0.0, velocity: Vector3 = ..., grounded: bool = True, crouch: typing.SupportsFloat | typing.SupportsIndex = 0.0, ahead: collections.abc.Sequence[HumanoidAnimator.Motion.Ahead] = []) -> None:
            ...
        @property
        def ahead(self) -> list[HumanoidAnimator.Motion.Ahead]:
            """
            Where the body will be over the next second, soonest first: without it the velocity is taken to last. A copy: assign a list to change it.
            """
        @ahead.setter
        def ahead(self, arg1: collections.abc.Sequence[HumanoidAnimator.Motion.Ahead]) -> None:
            ...
        @property
        def crouch(self) -> float:
            """
            0 upright, 1 a deep crouch.
            """
        @crouch.setter
        def crouch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def position(self) -> Vector3:
            """
            On the ground, between the feet.
            """
        @position.setter
        def position(self, arg0: Vector3) -> None:
            ...
        @property
        def yaw(self) -> float:
            """
            0 faces +Z, positive turns left.
            """
        @yaw.setter
        def yaw(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    @staticmethod
    def create(model: Object3D) -> HumanoidAnimator:
        """
        Raises ValueError for a model without a human skeleton.
        """
    def foot(self, left: bool) -> HumanoidAnimator.Foot:
        ...
    def look_at(self, target: Vector3 | None) -> None:
        """
        The head, and a little of the chest, turn to a point in world space. None: straight ahead.
        """
    def on_footstep(self, callback: collections.abc.Callable[[bool, Vector3, typing.SupportsFloat | typing.SupportsIndex], None]) -> None:
        """
        callback(left, position, strength), when a foot comes down; strength is 0 to 1.
        """
    def play(self, gesture: HumanoidGesture) -> None:
        """
        Blends a gesture over whatever the body does, in place of the one before it.
        """
    def reset(self, motion: HumanoidAnimator.Motion) -> None:
        """
        Stand still here, forgetting every motion before.
        """
    @typing.overload
    def set_ground(self, controller: ...) -> None:
        """
        Step on what the controller collides with.
        """
    @typing.overload
    def set_ground(self, probe: collections.abc.Callable[[Vector3, typing.SupportsFloat | typing.SupportsIndex], tuple[Vector3, Vector3] | None]) -> None:
        """
        probe(start, distance) -> (point, normal) of the surface straight below `start`, at most `distance` down, or None over a drop. None: flat ground.
        """
    def stop(self) -> None:
        """
        Ends it.
        """
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex, motion: HumanoidAnimator.Motion) -> None:
        """
        Place the model first.
        """
    @property
    def phase(self) -> float:
        """
        0 to 1 over a left and a right step; 0 is the left foot coming down.
        """
    @property
    def playing(self) -> str:
        """
        Its name; empty once it ends or is let go.
        """
    @property
    def rig(self) -> HumanoidRig:
        ...
class HumanoidGesture:
    """
    Something a HumanoidAnimator does besides walking. Lengths are those of a person of 1.78 m and follow the model's size; angles are degrees. Places and directions of a hand and a foot are given as for the left one, +X away from the body, +Y up, +Z forward, and mirrored for the right.
    """
    class Foot:
        def __init__(self) -> None:
            ...
        @property
        def at(self) -> Vector3:
            """
            The sole under the ankle, from the body's place on the ground.
            """
        @at.setter
        def at(self, arg0: Vector3) -> None:
            ...
        @property
        def out(self) -> float:
            """
            Turned outwards.
            """
        @out.setter
        def out(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def pitch(self) -> float:
            """
            Toes up.
            """
        @pitch.setter
        def pitch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Hand:
        class To:
            """
            What the hand keeps its place to.
            
            Members:
            
              Shoulder
            
              Chest
            
              Head
            
              Hips
            
              Thigh
            
              World
            """
            Chest: typing.ClassVar[HumanoidGesture.Hand.To]  # value = <To.Chest: 1>
            Head: typing.ClassVar[HumanoidGesture.Hand.To]  # value = <To.Head: 2>
            Hips: typing.ClassVar[HumanoidGesture.Hand.To]  # value = <To.Hips: 3>
            Shoulder: typing.ClassVar[HumanoidGesture.Hand.To]  # value = <To.Shoulder: 0>
            Thigh: typing.ClassVar[HumanoidGesture.Hand.To]  # value = <To.Thigh: 4>
            World: typing.ClassVar[HumanoidGesture.Hand.To]  # value = <To.World: 5>
            __members__: typing.ClassVar[dict[str, HumanoidGesture.Hand.To]]  # value = {'Shoulder': <To.Shoulder: 0>, 'Chest': <To.Chest: 1>, 'Head': <To.Head: 2>, 'Hips': <To.Hips: 3>, 'Thigh': <To.Thigh: 4>, 'World': <To.World: 5>}
            def __eq__(self, other: typing.Any) -> bool:
                ...
            def __getstate__(self) -> int:
                ...
            def __hash__(self) -> int:
                ...
            def __index__(self) -> int:
                ...
            def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
                ...
            def __int__(self) -> int:
                ...
            def __ne__(self, other: typing.Any) -> bool:
                ...
            def __repr__(self) -> str:
                ...
            def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
                ...
            def __str__(self) -> str:
                ...
            @property
            def name(self) -> str:
                ...
            @property
            def value(self) -> int:
                ...
        to: HumanoidGesture.Hand.To
        @staticmethod
        def arm(upper: Vector3, fore: Vector3) -> HumanoidGesture.Hand:
            """
            An arm given by the directions of its two halves.
            """
        def __init__(self) -> None:
            ...
        def fist(self, index: bool = False, thumb: bool = False) -> HumanoidGesture.Hand:
            """
            A fist; the index finger or the thumb may stay out.
            """
        @property
        def at(self) -> Vector3:
            """
            The wrist.
            """
        @at.setter
        def at(self, arg0: Vector3) -> None:
            ...
        @property
        def curl(self) -> typing.Annotated[list[float], "FixedSize(5)"]:
            """
            Thumb to little finger: 0 straight, 1 closed. Assign the whole list.
            """
        @curl.setter
        def curl(self, arg0: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(5)"]) -> None:
            ...
        @property
        def elbow(self) -> Vector3:
            """
            The way the elbow points.
            """
        @elbow.setter
        def elbow(self, arg0: Vector3) -> None:
            ...
        @property
        def fingers(self) -> Vector3:
            """
            The way they point.
            """
        @fingers.setter
        def fingers(self, arg0: Vector3) -> None:
            ...
        @property
        def palm(self) -> Vector3:
            """
            The way it faces.
            """
        @palm.setter
        def palm(self, arg0: Vector3) -> None:
            ...
        @property
        def raised(self) -> float:
            """
            The shoulder, up.
            """
        @raised.setter
        def raised(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def reach(self) -> float:
            """
            The shoulder, forward.
            """
        @reach.setter
        def reach(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Moment:
        """
        What a pose may depend on.
        """
        def ground(self, seen: Vector3) -> float | None:
            """
            How high over the feet the scene is below a point the body sees, or None.
            """
        def scene(self, seen: Vector3) -> Vector3:
            """
            And back.
            """
        def seen(self, world: Vector3) -> Vector3:
            """
            A point of the scene as the body sees it: left, up, forward.
            """
        @property
        def position(self) -> Vector3:
            ...
        @property
        def size(self) -> float:
            """
            Lengths in the scene for one here.
            """
        @property
        def time(self) -> float:
            """
            Seconds since it began.
            """
        @property
        def weight(self) -> float:
            """
            0 to 1 while it blends in and out.
            """
        @property
        def yaw(self) -> float:
            ...
    class Pose:
        """
        How the body differs from what it does anyway.
        """
        head: Vector3
        left: HumanoidGesture.Hand | None
        left_foot: HumanoidGesture.Foot | None
        pelvis: Vector3
        right: HumanoidGesture.Hand | None
        right_foot: HumanoidGesture.Foot | None
        def __init__(self) -> None:
            ...
        @property
        def chest(self) -> Vector3:
            """
            Forward, turned left, leaning left; as the head and the pelvis.
            """
        @chest.setter
        def chest(self, arg0: Vector3) -> None:
            ...
        @property
        def hips(self) -> Vector3:
            """
            Moved left, up, forward.
            """
        @hips.setter
        def hips(self, arg0: Vector3) -> None:
            ...
    name: str
    standing: bool
    @staticmethod
    def beckon() -> HumanoidGesture:
        ...
    @staticmethod
    def bow() -> HumanoidGesture:
        ...
    @staticmethod
    def cheer() -> HumanoidGesture:
        ...
    @staticmethod
    def clap() -> HumanoidGesture:
        ...
    @staticmethod
    def cross_arms() -> HumanoidGesture:
        ...
    @staticmethod
    def dance() -> HumanoidGesture:
        ...
    @staticmethod
    def hands_on_hips() -> HumanoidGesture:
        ...
    @staticmethod
    def kneel() -> HumanoidGesture:
        ...
    @staticmethod
    def named(name: str) -> HumanoidGesture | None:
        """
        One of the above as it is without arguments, or None.
        """
    @staticmethod
    def names() -> list[str]:
        """
        The names named() knows.
        """
    @staticmethod
    def nod() -> HumanoidGesture:
        ...
    @staticmethod
    def pick_up() -> HumanoidGesture:
        ...
    @staticmethod
    def point(target: Vector3 | None = None) -> HumanoidGesture:
        """
        Straight ahead, or at a point in the scene.
        """
    @staticmethod
    def salute() -> HumanoidGesture:
        ...
    @staticmethod
    def shake_head() -> HumanoidGesture:
        ...
    @staticmethod
    def shrug() -> HumanoidGesture:
        ...
    @staticmethod
    def sit(seat: typing.SupportsFloat | typing.SupportsIndex | None = None) -> HumanoidGesture:
        """
        On a seat of this height behind the feet, or on what the animator's ground has there.
        """
    @staticmethod
    def stretch() -> HumanoidGesture:
        ...
    @staticmethod
    def talk() -> HumanoidGesture:
        ...
    @staticmethod
    def think() -> HumanoidGesture:
        ...
    @staticmethod
    def thumbs_up() -> HumanoidGesture:
        ...
    @staticmethod
    def wave() -> HumanoidGesture:
        ...
    def __init__(self, name: str, pose: collections.abc.Callable[[HumanoidGesture.Moment], HumanoidGesture.Pose], length: typing.SupportsFloat | typing.SupportsIndex = 0.0, blend_in: typing.SupportsFloat | typing.SupportsIndex = 0.3499999940395355, blend_out: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, standing: bool = False) -> None:
        """
        pose(moment) -> Pose, asked every frame. length 0: until stop(). standing: it needs the hips or the feet, and ends when the body moves off.
        """
    @property
    def blend_in(self) -> float:
        ...
    @blend_in.setter
    def blend_in(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def blend_out(self) -> float:
        ...
    @blend_out.setter
    def blend_out(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def length(self) -> float:
        ...
    @length.setter
    def length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pose(self) -> collections.abc.Callable[[HumanoidGesture.Moment], HumanoidGesture.Pose]:
        """
        The function of the Moment: call it in a pose of your own to build on a ready-made one.
        """
    @pose.setter
    def pose(self, arg0: collections.abc.Callable[[HumanoidGesture.Moment], HumanoidGesture.Pose]) -> None:
        ...
class HumanoidModel:
    """
    threepp's own character: an android, 1.77 m tall.
    """
    @staticmethod
    def create(shell: Color = ..., accent: Color = ..., glow: Color = ...) -> Group:
        """
        Standing at its origin, facing +Z. `glow` is the colour of the eyes, the ears and the light on the chest.
        """
class HumanoidRig:
    """
    Which bone of a skinned model is which part of a human body.
    """
    class Joint:
        """
        Members:
        
          Pelvis
        
          Spine1
        
          Spine2
        
          Spine3
        
          Neck
        
          Head
        
          ClavicleL
        
          UpperArmL
        
          LowerArmL
        
          HandL
        
          ThighL
        
          CalfL
        
          FootL
        
          ToeL
        
          ClavicleR
        
          UpperArmR
        
          LowerArmR
        
          HandR
        
          ThighR
        
          CalfR
        
          FootR
        
          ToeR
        """
        CalfL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.CalfL: 11>
        CalfR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.CalfR: 19>
        ClavicleL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.ClavicleL: 6>
        ClavicleR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.ClavicleR: 14>
        FootL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.FootL: 12>
        FootR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.FootR: 20>
        HandL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.HandL: 9>
        HandR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.HandR: 17>
        Head: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.Head: 5>
        LowerArmL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.LowerArmL: 8>
        LowerArmR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.LowerArmR: 16>
        Neck: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.Neck: 4>
        Pelvis: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.Pelvis: 0>
        Spine1: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.Spine1: 1>
        Spine2: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.Spine2: 2>
        Spine3: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.Spine3: 3>
        ThighL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.ThighL: 10>
        ThighR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.ThighR: 18>
        ToeL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.ToeL: 13>
        ToeR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.ToeR: 21>
        UpperArmL: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.UpperArmL: 7>
        UpperArmR: typing.ClassVar[HumanoidRig.Joint]  # value = <Joint.UpperArmR: 15>
        __members__: typing.ClassVar[dict[str, HumanoidRig.Joint]]  # value = {'Pelvis': <Joint.Pelvis: 0>, 'Spine1': <Joint.Spine1: 1>, 'Spine2': <Joint.Spine2: 2>, 'Spine3': <Joint.Spine3: 3>, 'Neck': <Joint.Neck: 4>, 'Head': <Joint.Head: 5>, 'ClavicleL': <Joint.ClavicleL: 6>, 'UpperArmL': <Joint.UpperArmL: 7>, 'LowerArmL': <Joint.LowerArmL: 8>, 'HandL': <Joint.HandL: 9>, 'ThighL': <Joint.ThighL: 10>, 'CalfL': <Joint.CalfL: 11>, 'FootL': <Joint.FootL: 12>, 'ToeL': <Joint.ToeL: 13>, 'ClavicleR': <Joint.ClavicleR: 14>, 'UpperArmR': <Joint.UpperArmR: 15>, 'LowerArmR': <Joint.LowerArmR: 16>, 'HandR': <Joint.HandR: 17>, 'ThighR': <Joint.ThighR: 18>, 'CalfR': <Joint.CalfR: 19>, 'FootR': <Joint.FootR: 20>, 'ToeR': <Joint.ToeR: 21>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    def node(self, joint: HumanoidRig.Joint) -> Object3D:
        """
        The node of a joint, or None: for its place, or to hang something on.
        """
    def rest_position(self, joint: HumanoidRig.Joint) -> Vector3:
        """
        Where a joint is in the rest pose, in the model's frame.
        """
    @property
    def ankle_height(self) -> float:
        """
        Of the ankle over the sole.
        """
    @property
    def hip_height(self) -> float:
        ...
    @property
    def leg_length(self) -> float:
        """
        Hip to ankle.
        """
class IcosahedronGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, detail: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
class IcpOptions:
    def __init__(self) -> None:
        ...
    @property
    def max_correspondence_distance(self) -> float:
        ...
    @max_correspondence_distance.setter
    def max_correspondence_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_iterations(self) -> int:
        ...
    @max_iterations.setter
    def max_iterations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def min_correspondence_distance(self) -> float:
        ...
    @min_correspondence_distance.setter
    def min_correspondence_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def robust_sigma(self) -> float:
        ...
    @robust_sigma.setter
    def robust_sigma(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rotation_tolerance(self) -> float:
        ...
    @rotation_tolerance.setter
    def rotation_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def translation_tolerance(self) -> float:
        ...
    @translation_tolerance.setter
    def translation_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class IcpResult:
    def __repr__(self) -> str:
        ...
    @property
    def converged(self) -> bool:
        ...
    @property
    def correspondences(self) -> int:
        ...
    @property
    def iterations(self) -> int:
        ...
class IkController:
    """
    Moves a Robot toward its goals, one control step at a time, inside its limits: joint range, speed and acceleration, and a clearance to itself and to obstacles.
    
    It keeps the joint speeds from one step to the next, looks one step ahead and no further, and only reads the robot: pass joint_values() on to it.
    """
    def __init__(self, robot: Robot, options: IkControllerOptions = ...) -> None:
        ...
    def add_goal(self, link: str, task: IkTask = IkTask.Pose, weight: typing.SupportsFloat | typing.SupportsIndex = 1.0, offset: Matrix4 = ..., axis: Vector3 = ...) -> IkGoal:
        """
        Follow the link's own frame, or a point fixed to it by `offset`. The goal starts out as where that is now. `axis` is the link's axis that an AxisAlign goal aims.
        """
    @typing.overload
    def add_obstacle(self, shape: ConvexShape, pose: Matrix4 = ...) -> int:
        """
        Something to keep clear of, in the robot's parent frame. Returns its number.
        """
    @typing.overload
    def add_obstacle(self, field: DistanceField, pose: Matrix4 = ...) -> int:
        """
        Something of any shape to keep clear of: a shelf, a room, a scan. The robot is kept clear of it as the field has it, so the cells should be smaller than the clearance. What lies outside the field is not seen.
        """
    @typing.overload
    def allow_contact(self, link: str, obstacle: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Let a link come as close to an obstacle as it likes.
        """
    @typing.overload
    def allow_contact(self, a: str, b: str) -> None:
        """
        Let two links come as close as they like.
        """
    def base_pose(self) -> Matrix4:
        """
        Where the base is: the robot's own matrix unless the base is free.
        """
    def joint_speeds(self) -> list[float]:
        ...
    def joint_values(self) -> list[float]:
        """
        By global dof, as Robot.set_joint_values takes them.
        """
    def move_obstacle(self, obstacle: typing.SupportsInt | typing.SupportsIndex, pose: Matrix4) -> None:
        """
        Where the obstacle will be when the next step ends.
        """
    def remove_goal(self, goal: IkGoal) -> None:
        """
        The goal must not be used afterwards.
        """
    def remove_obstacle(self, obstacle: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def reset(self) -> None:
        """
        Take the posture and the place of the robot as they are, at rest.
        """
    def set_joint_value(self, dof: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set a joint that no goal moves, such as a gripper's.
        """
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> IkStep:
        """
        One control step of `dt` seconds.
        """
class IkControllerOptions:
    def __init__(self) -> None:
        ...
    @property
    def clearance(self) -> float:
        """
        What the robot keeps between its own parts and between itself and the obstacles, in metres. Two of its own parts that are closer than this when it starts are not pushed apart: they come no closer.
        """
    @clearance.setter
    def clearance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def damping(self) -> float:
        """
        More is calmer near a singularity, less is more exact. Must be > 0.
        """
    @damping.setter
    def damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def free_base(self) -> bool:
        """
        Whether the base moves too.
        """
    @free_base.setter
    def free_base(self, arg0: bool) -> None:
        ...
    @property
    def joint_accelerations(self) -> list[float]:
        """
        One for each joint instead, by global dof. A list COPY in both directions.
        """
    @joint_accelerations.setter
    def joint_accelerations(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def locked_dofs(self) -> list[int]:
        """
        Joints that stay where they are. A list COPY in both directions.
        """
    @locked_dofs.setter
    def locked_dofs(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def max_base_acceleration(self) -> float:
        ...
    @max_base_acceleration.setter
    def max_base_acceleration(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_base_speed(self) -> float:
        """
        m/s and rad/s
        """
    @max_base_speed.setter
    def max_base_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_joint_acceleration(self) -> float:
        """
        rad/s^2, or m/s^2 for a slide. A URDF does not say what its joints can do, so the default is a guess to replace: about right for a collaborative arm.
        """
    @max_joint_acceleration.setter
    def max_joint_acceleration(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_joint_speed(self) -> float:
        """
        A cap for running slower than the robot can; zero leaves its own limits.
        """
    @max_joint_speed.setter
    def max_joint_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def orientation_tolerance(self) -> float:
        """
        radians
        """
    @orientation_tolerance.setter
    def orientation_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def orientation_weight(self) -> float:
        ...
    @orientation_weight.setter
    def orientation_weight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def position_tolerance(self) -> float:
        """
        metres
        """
    @position_tolerance.setter
    def position_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rest_pose(self) -> list[float]:
        """
        A posture to drift toward with whatever the goals leave over, by global dof. A list COPY in both directions.
        """
    @rest_pose.setter
    def rest_pose(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def rest_pose_rate(self) -> float:
        """
        The share of the way left to rest_pose that goes per second.
        """
    @rest_pose_rate.setter
    def rest_pose_rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class IkGoal:
    """
    Something for the robot to do; made by IkController.add_goal().
    """
    @property
    def orientation_error(self) -> float:
        """
        radians, after the last step
        """
    @property
    def position_error(self) -> float:
        """
        metres, after the last step
        """
    @property
    def target(self) -> Matrix4:
        """
        Where the link should be when the next step ends (Matrix4, in the robot's parent frame). A Position goal reads only the position of it.
        """
    @target.setter
    def target(self, arg0: Matrix4) -> None:
        ...
    @property
    def target_axis(self) -> Vector3:
        """
        AxisAlign only.
        """
    @target_axis.setter
    def target_axis(self, arg0: Vector3) -> None:
        ...
    @property
    def weight(self) -> float:
        """
        Against the other goals.
        """
    @weight.setter
    def weight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class IkOptions:
    task: IkTask
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def damping(self) -> float:
        """
        The damping that remains when the error is gone: more follows a target through a singularity more calmly, less more exactly. Must be > 0.
        """
    @damping.setter
    def damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def locked_dofs(self) -> list[int]:
        """
        Global indices of chain joints the solver must leave where they are, such as a waist two arms share. Read when the solver is made. A list COPY in both directions, like rest_pose.
        """
    @locked_dofs.setter
    def locked_dofs(self, arg0: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    @property
    def max_iterations(self) -> int:
        """
        Per attempt. Every solve takes at least one step, so a target that creeps by less than the tolerance is still followed smoothly.
        """
    @max_iterations.setter
    def max_iterations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_joint_speed(self) -> float:
        """
        Joint speed cap in rad/s or m/s, for running slower than the robot can. With a dt, each joint is held to the lower of this and its own limit (Robot.get_joint_speed_limit); zero leaves only its own. A tool that cannot keep up falls behind on the straight line to the target, not off it.
        """
    @max_joint_speed.setter
    def max_joint_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def null_space_damping(self) -> float:
        """
        Damping for the null-space PROJECTION. Keep it small, or the posture bias leaks into the tool pose.
        """
    @null_space_damping.setter
    def null_space_damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def orientation_tolerance(self) -> float:
        """
        radians
        """
    @orientation_tolerance.setter
    def orientation_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def orientation_weight(self) -> float:
        """
        Weight on the orientation rows relative to position. Below 1 the solver reaches the point first and straightens up after, which reads as natural motion.
        """
    @orientation_weight.setter
    def orientation_weight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def position_tolerance(self) -> float:
        """
        metres
        """
    @position_tolerance.setter
    def position_tolerance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rest_pose(self) -> list[float]:
        """
        Rest posture, indexed by GLOBAL dof like every other joint vector. A list COPY in both directions: assign the property to change it; appending to, or indexing into, what the getter returned changes nothing.
        """
    @rest_pose.setter
    def rest_pose(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def rest_pose_gain(self) -> float:
        """
        Null-space rest-posture pull: the share of the way to rest_pose that one iteration goes; zero disables it. Only does anything on a redundant arm. A control loop makes about one pull per call, so the faster the loop, the smaller this should be.
        """
    @rest_pose_gain.setter
    def rest_pose_gain(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def restarts(self) -> int:
        """
        How many other starting postures to try when the solve from q does not converge. They are the same every time, so a solve repeats exactly. If none converges, the answer is the one found from q. Never used when a dt is given.
        """
    @restarts.setter
    def restarts(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def target_axis(self) -> Vector3:
        """
        AxisAlign only, in WORLD space.
        """
    @target_axis.setter
    def target_axis(self, arg0: Vector3) -> None:
        ...
    @property
    def tool_axis(self) -> Vector3:
        """
        AxisAlign only, in the TOOL frame (+Z is the URDF convention for an approach direction).
        """
    @tool_axis.setter
    def tool_axis(self, arg0: Vector3) -> None:
        ...
    @property
    def tool_link(self) -> str:
        """
        The link the solver drives; empty for the robot's end effector. Each solver keeps its own, so one Robot can carry several: a leg each on a quadruped, an arm each on a torso. Read when the solver is made.
        """
    @tool_link.setter
    def tool_link(self, arg0: str) -> None:
        ...
    @property
    def tool_offset(self) -> Matrix4:
        """
        Tool link -> tool centre point (Matrix4). The solve drives the TCP, so a tool of any length or mounting is described here rather than in the URDF.
        """
    @tool_offset.setter
    def tool_offset(self, arg0: Matrix4) -> None:
        ...
class IkResult:
    def __repr__(self) -> str:
        ...
    @property
    def converged(self) -> bool:
        """
        Both errors are inside tolerance, at the joint values returned: a step the speed limits cut short has not converged.
        """
    @property
    def iterations(self) -> int:
        """
        over all attempts
        """
    @property
    def orientation_error(self) -> float:
        """
        radians
        """
    @property
    def position_error(self) -> float:
        """
        metres
        """
    @property
    def restarts(self) -> int:
        """
        other starting postures tried
        """
class IkSolver:
    def __init__(self, robot: Robot, options: IkOptions = ...) -> None:
        """
        Damped-least-squares IK over the robot's root-to-tool chain.
        
        The chain, the joint ranges and the speed limits are read at construction, so a Robot that is re-parsed needs a fresh solver. Raises if `tool_link` is unknown.
        """
    def solve(self, q: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], target: typing.Any, dt: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> tuple[list[float], IkResult]:
        """
        Move q so that it puts the tool at `target` (Vector3 = point, Matrix4 = full pose). q is a FULL joint vector indexed by global dof; only `solved_dofs` are modified. Returns (new_q, IkResult) — the input list is left alone.
        
        With a `dt` in seconds this is one control step: no joint moves faster than its limit, and the arm never jumps to another configuration. Without one it searches for a posture, which may be far from q.
        """
    def tool_transform(self, q: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> Matrix4:
        """
        The tool centre point for a joint vector, in the robot's PARENT frame (FK composed with tool_offset). Call robot.update_matrix() first if the robot itself has moved.
        """
    @property
    def options(self) -> IkOptions:
        """
        Solver options. Reading gives a COPY — assign back to change them.
        """
    @options.setter
    def options(self, arg1: IkOptions) -> None:
        ...
    @property
    def solved_dofs(self) -> list[int]:
        """
        The DOF indices this solver is allowed to move: the joints that carry its tool, less locked_dofs.
        """
class IkStep:
    @property
    def clearance(self) -> float:
        """
        The closest the robot came to itself or to an obstacle, in metres; infinite when nothing was near.
        """
    @property
    def closest(self) -> tuple[str, str]:
        """
        The links that were, or the link and an empty name for an obstacle.
        """
    @property
    def reached(self) -> bool:
        """
        Every goal is within the tolerances.
        """
class IkTask:
    """
    How much of the tool pose the solve must reproduce.
    
    Members:
    
      Position : 3-DOF: reach the point, any orientation.
    
      AxisAlign : 5-DOF: reach the point AND aim the tool axis; spin about that axis is left free — what a drill, a suction cup or a symmetric two-finger grasp wants.
    
      Pose : 6-DOF: reproduce the full target transform.
    """
    AxisAlign: typing.ClassVar[IkTask]  # value = <IkTask.AxisAlign: 1>
    Pose: typing.ClassVar[IkTask]  # value = <IkTask.Pose: 2>
    Position: typing.ClassVar[IkTask]  # value = <IkTask.Position: 0>
    __members__: typing.ClassVar[dict[str, IkTask]]  # value = {'Position': <IkTask.Position: 0>, 'AxisAlign': <IkTask.AxisAlign: 1>, 'Pose': <IkTask.Pose: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ImagingSonar(Object3D, Sensor):
    """
    Forward-looking multibeam imaging sonar on the ray tracer, with the acoustics done properly: the sonar equation (source level, spreading + Francois-Garrison absorption, Lambert + facet-glint backscatter), coherent beamforming through a tapered array (sidelobes, conical beams, speckle), the pulse's matched filter, volume reverberation, noise after the array gain, and sea-surface multipath. A SonarFrame carries the level, the display value and the ground-truth label of every (beam, bin).
    
    Forward is local -Z, the array along local X; look_at() aims it. `materials` maps stable instance ids to AcousticMaterial. Pipelined: ping_begin after render(), ping_collect on a later frame. Vulkan only; render() once before the first ping.
    """
    def __init__(self, model: ImagingSonarModel = ...) -> None:
        ...
    def last_returns(self) -> dict:
        """
        Per-ray hits of the last ping (scan_lidar dict layout).
        """
    def ping(self, renderer: VulkanRenderer) -> SonarFrame:
        """
        One ping from the current pose -> SonarFrame. Blocks on the trace.
        """
    def ping_begin(self, renderer: VulkanRenderer) -> bool:
        ...
    def ping_collect(self, renderer: VulkanRenderer) -> typing.Any:
        """
        The fired ping's SonarFrame, or None when nothing was fired.
        """
    def ping_collect_async(self, renderer: VulkanRenderer) -> bool:
        """
        Take delivery of the trace and fold it on a worker thread; poll frame_ready, then take_frame().
        """
    def ping_ready(self, renderer: VulkanRenderer) -> bool:
        ...
    def rebuild(self) -> None:
        """
        Re-bake the ray table and beam patterns from model's geometry.
        """
    def reset_noise(self) -> None:
        ...
    def take_frame(self) -> typing.Any:
        """
        The asynchronously folded SonarFrame, or None while it is still folding.
        """
    @property
    def folding(self) -> bool:
        ...
    @property
    def frame_ready(self) -> bool:
        ...
    @property
    def last_origin(self) -> Vector3:
        ...
    @property
    def materials(self) -> AcousticMaterials:
        """
        AcousticMaterials; mutate in place.
        """
    @materials.setter
    def materials(self, arg0: AcousticMaterials) -> None:
        ...
    @property
    def model(self) -> ImagingSonarModel:
        """
        ImagingSonarModel; mutate in place. New fan geometry (fov, beams, beamwidths, taper, sampling, seed) is re-baked at the next ping.
        """
    @model.setter
    def model(self, arg0: ImagingSonarModel) -> None:
        ...
    @property
    def params(self) -> LidarParams:
        """
        The tracer's LidarParams (set up for the sonar).
        """
    @params.setter
    def params(self, arg0: LidarParams) -> None:
        ...
    @property
    def ping_count(self) -> int:
        ...
    @property
    def ping_pending(self) -> bool:
        ...
    @property
    def ray_count(self) -> int:
        ...
    @property
    def threads(self) -> int:
        ...
    @threads.setter
    def threads(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class ImagingSonarModel:
    """
    A forward-looking multibeam imaging sonar: transducer, fan geometry (baked at rebuild), range, water, noise, surface multipath and display controls.
    """
    horizontal_taper: ArrayTaper
    pulse: PulseKind
    surface_multipath: bool
    water: WaterProperties
    @staticmethod
    def blueview_m900() -> ImagingSonarModel:
        """
        900 kHz: 130 x 20 deg, 768 beams, 1 deg.
        """
    @staticmethod
    def gemini_720is() -> ImagingSonarModel:
        """
        720 kHz: 120 x 20 deg, 512 beams, 0.5 deg.
        """
    @staticmethod
    def oculus_m750d() -> ImagingSonarModel:
        """
        750 kHz: 130 x 20 deg, 512 beams, 1 deg.
        """
    @staticmethod
    def oculus_m750d_high() -> ImagingSonarModel:
        """
        1.2 MHz: 70 x 12 deg, 512 beams, 0.6 deg.
        """
    def __init__(self) -> None:
        ...
    def beam_bearing_deg(self, beam: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    @property
    def azimuth_oversample(self) -> int:
        ...
    @azimuth_oversample.setter
    def azimuth_oversample(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def beams(self) -> int:
        ...
    @beams.setter
    def beams(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bin_width(self) -> float:
        ...
    @property
    def dynamic_range_db(self) -> float:
        ...
    @dynamic_range_db.setter
    def dynamic_range_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def frequency(self) -> float:
        """
        Hz
        """
    @frequency.setter
    def frequency(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain_db(self) -> float:
        ...
    @gain_db.setter
    def gain_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def horizontal_beamwidth(self) -> float:
        ...
    @horizontal_beamwidth.setter
    def horizontal_beamwidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def horizontal_fov(self) -> float:
        ...
    @horizontal_fov.setter
    def horizontal_fov(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def housing_range(self) -> float:
        """
        Where the trace starts (the transducer's face); the blind zone still occludes.
        """
    @housing_range.setter
    def housing_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def incoherent_surface_loss_db(self) -> float:
        ...
    @incoherent_surface_loss_db.setter
    def incoherent_surface_loss_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_range(self) -> float:
        ...
    @max_range.setter
    def max_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_range(self) -> float:
        ...
    @min_range.setter
    def min_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def noise_spectrum_level_db(self) -> float:
        ...
    @noise_spectrum_level_db.setter
    def noise_spectrum_level_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pattern_span_beamwidths(self) -> float:
        ...
    @pattern_span_beamwidths.setter
    def pattern_span_beamwidths(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def range_bins(self) -> int:
        ...
    @range_bins.setter
    def range_bins(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def range_resolution(self) -> float:
        ...
    @range_resolution.setter
    def range_resolution(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def source_level_db(self) -> float:
        """
        dB re 1 uPa at 1 m
        """
    @source_level_db.setter
    def source_level_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def surface_rms_height(self) -> float:
        ...
    @surface_rms_height.setter
    def surface_rms_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def surface_y(self) -> float:
        ...
    @surface_y.setter
    def surface_y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tvg_spreading(self) -> float:
        ...
    @tvg_spreading.setter
    def tvg_spreading(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def vertical_beamwidth(self) -> float:
        ...
    @vertical_beamwidth.setter
    def vertical_beamwidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def vertical_samples(self) -> int:
        ...
    @vertical_samples.setter
    def vertical_samples(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def volume_backscatter_db(self) -> float:
        ...
    @volume_backscatter_db.setter
    def volume_backscatter_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wavelength(self) -> float:
        ...
class ImguiContext:
    """
    Dear ImGui on the canvas. Deprecated: tp.ui draws panels on either renderer without it.
    """
    def __init__(self, canvas: Canvas, renderer: typing.Any) -> None:
        """
        Dear ImGui UI. Pass the renderer (GLRenderer or VulkanRenderer); create the context AFTER the renderer. The same call works on both backends.
        """
    def render(self, draw: collections.abc.Callable[[], None]) -> None:
        """
        Build + draw one UI frame; call inside animate() after renderer.render().
        """
    @property
    def want_capture_keyboard(self) -> bool:
        ...
    @property
    def want_capture_mouse(self) -> bool:
        """
        True when the pointer is over UI — gate OrbitControls on `not ui.want_capture_mouse`.
        """
class Imu(Sensor):
    """
    Gyroscope + accelerometer attached to an Object3D. Its measurement frame is that node's world frame; register it with a PhysxWorld (world.register_sensor) AFTER adding the body it rides. Each substep it measures the body's angular velocity (rad/s) and the specific force at the sensor point (m/s^2, gravity reaction + lever-arm terms), in the sensor frame. A level body at rest reads accel (0, +9.81, 0); free fall reads ~0.
    """
    def __init__(self, node: typing.Any, rate_hz: typing.SupportsFloat | typing.SupportsIndex = 0.0, buffer_capacity: typing.SupportsInt | typing.SupportsIndex = 2048) -> None:
        """
        Attach an IMU to `node` (its world frame is the sensor frame). rate_hz=0 samples every physics substep; buffer_capacity is the ring depth (oldest dropped on overflow).
        """
    def drain(self) -> list[ImuSample]:
        """
        Move all buffered ImuSamples (oldest-first) out as a list; empties the buffer.
        """
    def drain_array(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Drain all buffered samples as a (N, 7) float64 numpy array with columns [t, gx, gy, gz, ax, ay, az]. Empties the buffer.
        """
    def latest(self) -> ImuSample | None:
        """
        The most recent ImuSample, or None. Survives drain().
        """
    def reset(self) -> None:
        """
        Re-arm after an episode reset or a noise change: clears the finite-difference history + buffer and re-seeds the noise from the current configs.
        """
    @property
    def accel_noise(self) -> NoiseModel:
        """
        NoiseModel for the accelerometer (m/s^2 units). Change then call reset().
        """
    @accel_noise.setter
    def accel_noise(self, arg0: NoiseModel) -> None:
        ...
    @property
    def attached(self) -> bool:
        """
        True while bound to a live rigid body. False before registering, after unregistering, and after the body was removed from the world (remove_actor) — sampling is a silent no-op in all three cases.
        """
    @property
    def available(self) -> int:
        """
        Number of buffered samples.
        """
    @property
    def gyro_noise(self) -> NoiseModel:
        """
        NoiseModel for the gyroscope (rad/s units). Change then call reset().
        """
    @gyro_noise.setter
    def gyro_noise(self, arg0: NoiseModel) -> None:
        ...
    @property
    def rate_hz(self) -> float:
        ...
    @rate_hz.setter
    def rate_hz(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ImuModel:
    """
    A named IMU noise model from a datasheet: `gyro` and `accel` NoiseModels (assign them to Imu.gyro_noise / Imu.accel_noise, then call reset()). Only the white-noise densities are datasheet figures; the parts publish no rate random walk in NoiseModel's units, so presets leave random_walk at zero. Imu's defaults ARE ImuModel.icm42688p().
    """
    @staticmethod
    def icm42688p() -> ImuModel:
        """
        TDK InvenSense ICM-42688-P: gyro 2.8 mdps/sqrt(Hz), accel 70 ug/sqrt(Hz) (datasheet DS-000347).
        """
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def accel(self) -> NoiseModel:
        """
        Accelerometer NoiseModel (m/s^2 units).
        """
    @accel.setter
    def accel(self, arg0: NoiseModel) -> None:
        ...
    @property
    def gyro(self) -> NoiseModel:
        """
        Gyroscope NoiseModel (rad/s units).
        """
    @gyro.setter
    def gyro(self, arg0: NoiseModel) -> None:
        ...
    @property
    def name(self) -> str:
        ...
class ImuSample:
    """
    One IMU measurement. t: sim time (s). angular_velocity: rad/s. linear_acceleration: specific force (m/s^2). Both in the sensor frame.
    """
    def __repr__(self) -> str:
        ...
    @property
    def angular_velocity(self) -> Vector3:
        ...
    @property
    def linear_acceleration(self) -> Vector3:
        ...
    @property
    def t(self) -> float:
        ...
class InstanceSway:
    """
    How an InstancedMesh's instances lean with scene.wind: a shear about each instance's foot, so the foot stays put and the rest moves in proportion to its height. The same motion on both renderers (on Vulkan the rays see it too); the instance matrices keep the rest pose.
    """
    def __init__(self, lean: typing.SupportsFloat | typing.SupportsIndex = 0.0, flutter: typing.SupportsFloat | typing.SupportsIndex = 0.0, flutter_hz: typing.SupportsFloat | typing.SupportsIndex = 1.0, pivot: typing.Any = None) -> None:
        ...
    @property
    def flutter(self) -> float:
        """
        Each instance's own quiver, per metre of height.
        """
    @flutter.setter
    def flutter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flutter_hz(self) -> float:
        """
        The quiver's rate; each instance draws its own near it.
        """
    @flutter_hz.setter
    def flutter_hz(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lean(self) -> float:
        """
        Sideways travel per metre of height above the foot, in a gust.
        """
    @lean.setter
    def lean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pivot(self) -> Vector3:
        """
        The foot in the geometry's frame. Parts of one plant given the same foot sway as one.
        """
    @pivot.setter
    def pivot(self, arg1: typing.Any) -> None:
        ...
class InstancedMesh(Mesh):
    def __init__(self, geometry: BufferGeometry, material: typing.Any, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def get_color_at(self, index: typing.SupportsInt | typing.SupportsIndex) -> Color:
        """
        The instance's colour. Raises before any set_color_at / set_colors (no instance colours).
        """
    def get_fade_at(self, index: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        The instance's fade (the mesh-wide one before any set_fade_at / set_fades).
        """
    def get_fade_complement_at(self, index: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def get_matrix_at(self, index: typing.SupportsInt | typing.SupportsIndex) -> Matrix4:
        ...
    def instance_color_needs_update(self) -> None:
        ...
    def instance_matrix_needs_update(self) -> None:
        ...
    def set_color_at(self, index: typing.SupportsInt | typing.SupportsIndex, color: Color) -> None:
        ...
    def set_colors(self, colors: numpy.ndarray, offset: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        """
        Write N instance colours in one call: instances offset .. offset+N-1. colors is a float32/float64 numpy array of shape (N, 3), the r, g, b each set_color_at's Color holds. Marks the instance colours for upload once, which set_color_at does not. Raises ValueError on a bad shape/dtype or offset + N past the instance capacity.
        """
    def set_count(self, count: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Draw the first `count` instances; ValueError past the instance capacity. Within the capacity the mesh was created with (Vulkan) this is a slot edit, not a structural rebuild, but it still walks the scene: fine on events, too dear every frame on a large scene; a pool that grows and shrinks often keeps a high-water count and parks the unused instances out of sight instead.
        """
    def set_fade_at(self, index: typing.SupportsInt | typing.SupportsIndex, fade: typing.SupportsFloat | typing.SupportsIndex, complement: bool = False) -> None:
        """
        Mesh.set_fade for one instance. The first call gives every instance its own fade (all fully drawn), which then replaces the mesh-wide set_fade. Marks the fades for upload.
        """
    def set_fades(self, fades: numpy.ndarray, offset: typing.SupportsInt | typing.SupportsIndex = 0, complement: typing.Any = False) -> None:
        """
        Fades for instances offset .. offset+N-1 in one call (Mesh.set_fade per instance). fades is a numpy array of shape (N,), values in [0, 1]; complement a bool for the whole run or a bool array of shape (N,). Marks the fades for upload. Raises ValueError on a bad shape or offset + N past the instance capacity.
        """
    def set_matrices(self, matrices: numpy.ndarray, offset: typing.SupportsInt | typing.SupportsIndex = 0, placed: bool = False) -> None:
        """
        Write N instance matrices in one call: instances offset .. offset+N-1. matrices is a float32/float64 numpy array, shape (N, 16) in Matrix4.elements order (column-major, what get_matrix_at(i).elements() holds) or (N, 4, 4) conventional row-major M[row, col] (transposed on copy). Marks the instance matrix for re-upload, which set_matrix_at does not, and records the rows written so a renderer refreshes only those. placed=True: these rows now hold other objects than before (a pool's slots handed on, or parked out of sight), not moved ones: no motion vectors, no moving-object history resets for them. Raises ValueError on a bad shape/dtype or offset + N past the instance capacity.
        """
    def set_matrix_at(self, index: typing.SupportsInt | typing.SupportsIndex, matrix: Matrix4) -> None:
        ...
    @property
    def bounding_sphere(self) -> typing.Any:
        """
        (centre, radius) of a sphere round all the instances, in the mesh's frame, or None. GLRenderer culls the whole mesh by it. None: it is worked out at the next render, from where the instances are then, and kept. Set it, or set None again, when instances move out of it.
        """
    @bounding_sphere.setter
    def bounding_sphere(self, arg1: tuple[Vector3, typing.SupportsFloat | typing.SupportsIndex] | None) -> None:
        ...
    @property
    def count(self) -> int:
        ...
    @property
    def sway(self) -> InstanceSway:
        """
        An InstanceSway to make the instances lean with scene.wind, or None (the default).
        """
    @sway.setter
    def sway(self, arg1: InstanceSway | None) -> None:
        ...
class Interpolation:
    """
    Keyframe interpolation mode.
    
    Members:
    
      DISCRETE
    
      LINEAR
    
      SMOOTH
    """
    DISCRETE: typing.ClassVar[Interpolation]  # value = <Interpolation.DISCRETE: 0>
    LINEAR: typing.ClassVar[Interpolation]  # value = <Interpolation.LINEAR: 1>
    SMOOTH: typing.ClassVar[Interpolation]  # value = <Interpolation.SMOOTH: 2>
    __members__: typing.ClassVar[dict[str, Interpolation]]  # value = {'DISCRETE': <Interpolation.DISCRETE: 0>, 'LINEAR': <Interpolation.LINEAR: 1>, 'SMOOTH': <Interpolation.SMOOTH: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Intersection:
    """
    One ray hit, as returned by Raycaster.intersect_object(s).
    """
    def __repr__(self) -> str:
        ...
    @property
    def distance(self) -> float:
        """
        Distance from the ray origin to the hit (world units).
        """
    @property
    def distance_to_ray(self) -> float | None:
        """
        For Points hits: the point's distance to the ray, else None.
        """
    @property
    def face_index(self) -> int | None:
        """
        Triangle index for a mesh hit, else None.
        """
    @property
    def index(self) -> int | None:
        """
        Vertex/segment index for a Points or Line hit, else None.
        """
    @property
    def instance_id(self) -> int | None:
        """
        Instance index for an InstancedMesh hit, else None.
        """
    @property
    def object(self) -> Object3D:
        """
        The intersected object: the same Python object you added to the scene. The hit keeps it alive.
        """
    @property
    def point(self) -> Vector3:
        """
        The hit point in world space.
        """
    @property
    def uv(self) -> Vector2 | None:
        """
        Interpolated uv at the hit when the geometry has uvs, else None.
        """
class IsoMesh:
    def __init__(self) -> None:
        ...
    @property
    def empty(self) -> bool:
        ...
    @property
    def normals(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N,3) float32 per-vertex normals.
        """
    @property
    def positions(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N,3) float32 vertex positions (3 per triangle, unwelded).
        """
class Joint:
    """
    A joint between two rigid bodies, or one body and the world (pass None for that side). fixed/revolute/prismatic/spherical ride one configured PxD6Joint; distance is a tether. The frame is world-space: anchor at `position`, hinge/slide axis along the frame's local X (`rotation` aims it). Valid only while its world lives.
    """
    class Params:
        """
        Everything a joint is configured with. Angles in radians, lengths in metres. The drive is force-mode PD: `target` acts through stiffness, `velocity` through damping. break_force / break_torque of 0 = unbreakable.
        """
        collide: bool
        limited: bool
        type: Joint.Type
        def __init__(self) -> None:
            ...
        @property
        def break_force(self) -> float:
            ...
        @break_force.setter
        def break_force(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def break_torque(self) -> float:
            ...
        @break_torque.setter
        def break_torque(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def cone_y(self) -> float:
            ...
        @cone_y.setter
        def cone_y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def cone_z(self) -> float:
            ...
        @cone_z.setter
        def cone_z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def damping(self) -> float:
            ...
        @damping.setter
        def damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lower(self) -> float:
            ...
        @lower.setter
        def lower(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def max_force(self) -> float:
            ...
        @max_force.setter
        def max_force(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stiffness(self) -> float:
            ...
        @stiffness.setter
        def stiffness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def target(self) -> float:
            ...
        @target.setter
        def target(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def twist_lower(self) -> float:
            """
            SPHERICAL with limited: the twist about the frame's X is bounded to [twist_lower, twist_upper] radians when twist_lower < twist_upper (left equal, the twist is free).
            """
        @twist_lower.setter
        def twist_lower(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def twist_upper(self) -> float:
            ...
        @twist_upper.setter
        def twist_upper(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def upper(self) -> float:
            ...
        @upper.setter
        def upper(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def velocity(self) -> float:
            ...
        @velocity.setter
        def velocity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Type:
        """
        Members:
        
          FIXED
        
          REVOLUTE
        
          PRISMATIC
        
          SPHERICAL
        
          DISTANCE
        """
        DISTANCE: typing.ClassVar[Joint.Type]  # value = <Type.DISTANCE: 4>
        FIXED: typing.ClassVar[Joint.Type]  # value = <Type.FIXED: 0>
        PRISMATIC: typing.ClassVar[Joint.Type]  # value = <Type.PRISMATIC: 2>
        REVOLUTE: typing.ClassVar[Joint.Type]  # value = <Type.REVOLUTE: 1>
        SPHERICAL: typing.ClassVar[Joint.Type]  # value = <Type.SPHERICAL: 3>
        __members__: typing.ClassVar[dict[str, Joint.Type]]  # value = {'FIXED': <Type.FIXED: 0>, 'REVOLUTE': <Type.REVOLUTE: 1>, 'PRISMATIC': <Type.PRISMATIC: 2>, 'SPHERICAL': <Type.SPHERICAL: 3>, 'DISTANCE': <Type.DISTANCE: 4>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    def __init__(self, world: ..., body_a: typing.Any, body_b: typing.Any, position: Vector3, rotation: Quaternion = ..., params: Joint.Params = ...) -> None:
        """
        Create a joint in `world` between body_a and body_b (either may be None, meaning the world itself — not both). Each is a RigidBody or an ArticulationLink; a joint between two links of the same articulation closes a kinematic loop. Default params are a fixed weld.
        """
    def break_wrench(self) -> tuple[Vector3, Vector3]:
        """
        (force N, torque N*m) the solver applied on the step that BROKE the joint - the true failure load, past the break threshold. Zero until broken.
        """
    def reaction(self) -> tuple[Vector3, Vector3]:
        """
        (force N, torque N*m) the solver applied to hold the constraint on the last step, world axes. Zero once broken - the failure load is break_wrench().
        """
    def set_drive_target(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        PD setpoint along the motion axis (radians / metres). Acts through stiffness — inert at zero stiffness.
        """
    def set_drive_velocity(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Velocity setpoint (rad/s or m/s). Acts through damping.
        """
    @property
    def broken(self) -> bool:
        """
        True once the solver exceeded the break threshold; the constraint never comes back.
        """
    @property
    def position(self) -> float:
        """
        The joint coordinate: radians (revolute / a spherical's twist), metres (prismatic), anchor distance (distance).
        """
    @property
    def type(self) -> Joint.Type:
        ...
    @property
    def velocity(self) -> float:
        """
        Its rate: rad/s or m/s, same convention as position.
        """
class JointEncoder(Sensor):
    """
    Joint position/velocity encoder on an articulation link's inbound joint. Adds what a real encoder has and Articulation.joint_positions does not: tick quantization, noise, rate gating and buffering.
    """
    @typing.overload
    def __init__(self, node: typing.Any, link: ..., rate_hz: typing.SupportsFloat | typing.SupportsIndex = 0.0, buffer_capacity: typing.SupportsInt | typing.SupportsIndex = 2048) -> None:
        """
        Attach to `node` (normally the mesh bound to the joint's child link) and measure `link`'s inbound joint. Raises if `link` is the root.
        """
    @typing.overload
    def __init__(self, node: typing.Any, joint: ..., rate_hz: typing.SupportsFloat | typing.SupportsIndex = 0.0, buffer_capacity: typing.SupportsInt | typing.SupportsIndex = 2048) -> None:
        """
        The same encoder on a plain Joint: the coordinate is the joint's scalar axis (twist for a hinge, displacement for a slider, anchor distance for a tether).
        """
    def drain(self) -> list[JointSample]:
        """
        Move all buffered JointSamples (oldest-first) out as a list; empties the buffer.
        """
    def drain_array(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        Drain all buffered samples as a (N, 3) float64 numpy array with columns [t, position, velocity]. Empties the buffer.
        """
    def latest(self) -> JointSample | None:
        """
        The most recent JointSample, or None. Survives drain().
        """
    def reset(self) -> None:
        """
        Re-arm after an episode reset: clear the buffer and differentiation history and re-seed the noise.
        """
    def set_counts_per_rev(self, counts: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Set `resolution` from a rotary encoder's counts per revolution.
        """
    @property
    def available(self) -> int:
        """
        Number of buffered samples.
        """
    @property
    def differentiate_velocity(self) -> bool:
        """
        True (default): differentiate the quantized, noisy position, as a real encoder-fed controller does. False: report the simulator's true velocity.
        """
    @differentiate_velocity.setter
    def differentiate_velocity(self, arg0: bool) -> None:
        ...
    @property
    def position_noise(self) -> NoiseModel:
        """
        Position noise; only the X component of each Vector3 is used.
        """
    @position_noise.setter
    def position_noise(self, arg0: NoiseModel) -> None:
        ...
    @property
    def rate_hz(self) -> float:
        ...
    @rate_hz.setter
    def rate_hz(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def resolution(self) -> float:
        """
        Quantization step: rad (revolute) or m (prismatic) per tick. 0 = ideal continuous encoder.
        """
    @resolution.setter
    def resolution(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def velocity_noise(self) -> NoiseModel:
        """
        Velocity noise; applied only when differentiate_velocity is False.
        """
    @velocity_noise.setter
    def velocity_noise(self, arg0: NoiseModel) -> None:
        ...
class JointInfo:
    def __repr__(self) -> str:
        ...
    @property
    def axis(self) -> Vector3:
        ...
    @property
    def child(self) -> str:
        ...
    @property
    def max_speed(self) -> float | None:
        """
        Speed limit in rad/s or m/s (URDF <limit velocity>), or None.
        """
    @property
    def name(self) -> str:
        ...
    @property
    def parent(self) -> str:
        ...
    @property
    def range(self) -> typing.Any:
        ...
    @property
    def type(self) -> JointType:
        ...
class JointRange:
    def __repr__(self) -> str:
        ...
    def clamp(self, value: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def mid(self) -> float:
        ...
    @property
    def max(self) -> float:
        ...
    @property
    def min(self) -> float:
        ...
class JointSample:
    """
    One encoder reading. Units follow the joint: rad and rad/s for a revolute joint, m and m/s for a prismatic one.
    """
    def __repr__(self) -> str:
        ...
    @property
    def position(self) -> float:
        ...
    @property
    def t(self) -> float:
        ...
    @property
    def velocity(self) -> float:
        ...
class JointType:
    """
    Members:
    
      Revolute
    
      Prismatic
    
      Fixed
    """
    Fixed: typing.ClassVar[JointType]  # value = <JointType.Fixed: 2>
    Prismatic: typing.ClassVar[JointType]  # value = <JointType.Prismatic: 1>
    Revolute: typing.ClassVar[JointType]  # value = <JointType.Revolute: 0>
    __members__: typing.ClassVar[dict[str, JointType]]  # value = {'Revolute': <JointType.Revolute: 0>, 'Prismatic': <JointType.Prismatic: 1>, 'Fixed': <JointType.Fixed: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Junction:
    """
    How a road's traffic enters the earlier roads it meets, which is what the marks there tell.
    
    Members:
    
      Auto : GiveWay for a road wide enough to have lines, Driveway for a gravel or a narrow one.
    
      GiveWay : A row of teeth.
    
      Stop : A broad line.
    
      Equal : No priority, give way to the right: every centre line breaks.
    
      Driveway : The earlier road's lines run on past it.
    """
    Auto: typing.ClassVar[Junction]  # value = <Junction.Auto: 0>
    Driveway: typing.ClassVar[Junction]  # value = <Junction.Driveway: 4>
    Equal: typing.ClassVar[Junction]  # value = <Junction.Equal: 3>
    GiveWay: typing.ClassVar[Junction]  # value = <Junction.GiveWay: 1>
    Stop: typing.ClassVar[Junction]  # value = <Junction.Stop: 2>
    __members__: typing.ClassVar[dict[str, Junction]]  # value = {'Auto': <Junction.Auto: 0>, 'GiveWay': <Junction.GiveWay: 1>, 'Stop': <Junction.Stop: 2>, 'Equal': <Junction.Equal: 3>, 'Driveway': <Junction.Driveway: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class KeyframeTrack:
    def make_additive(self) -> None:
        """
        Convert this track's values to deltas from its first frame (for additive layering).
        """
    def set_interpolation(self, interpolation: Interpolation) -> None:
        ...
    @property
    def interpolation(self) -> Interpolation:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def times(self) -> list[float]:
        ...
    @property
    def value_type_name(self) -> str:
        ...
    @property
    def values(self) -> list[float]:
        ...
class LOD(Object3D):
    """
    Shows one of its levels by the distance to the camera. The renderers choose it, unless auto_update is off.
    """
    auto_update: bool
    def __init__(self) -> None:
        ...
    def add_level(self, object: typing.Any, distance: typing.SupportsFloat | typing.SupportsIndex = 0.0, hysteresis: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Show `object` from `distance` on. hysteresis, a fraction of that distance, keeps the level until the camera is that much nearer than where it came in.
        """
    def update(self, camera: typing.Any) -> None:
        """
        Choose the level for this camera now.
        """
    @property
    def current_level(self) -> int:
        ...
    @property
    def distances(self) -> list[float]:
        """
        Where each level begins; children holds their objects.
        """
class Ladder(Group):
    """
    A ladder that goes up +y from its foot on the floor, with the side it is climbed from towards +z. The same params give the same ladder. CharacterController.add_ladder makes one that the android climbs.
    """
    def __init__(self, params: LadderParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for all of it. PhysxWorld.add_collider_boxes makes a body of them.
        """
    @property
    def params(self) -> LadderParams:
        """
        A copy: a ladder does not change.
        """
    @property
    def rung_radius(self) -> float:
        ...
    @property
    def rungs(self) -> list[Vector3]:
        """
        Their middles from the lowest up, in the ladder's frame.
        """
    @property
    def spacing(self) -> float:
        """
        From rung to rung along the stiles.
        """
class LadderKind:
    """
    Members:
    
      Steel : Flat bar stiles and round rungs, welded.
    
      Aluminium : Box section stiles and ribbed rungs, on rubber feet.
    
      Timber : Turned rungs let through the stiles.
    """
    Aluminium: typing.ClassVar[LadderKind]  # value = <LadderKind.Aluminium: 1>
    Steel: typing.ClassVar[LadderKind]  # value = <LadderKind.Steel: 0>
    Timber: typing.ClassVar[LadderKind]  # value = <LadderKind.Timber: 2>
    __members__: typing.ClassVar[dict[str, LadderKind]]  # value = {'Steel': <LadderKind.Steel: 0>, 'Aluminium': <LadderKind.Aluminium: 1>, 'Timber': <LadderKind.Timber: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LadderParams:
    """
    Lengths in metres.
    """
    color: Color
    kind: LadderKind
    @staticmethod
    def leaning(height: typing.SupportsFloat | typing.SupportsIndex, kind: LadderKind = LadderKind.Aluminium) -> LadderParams:
        """
        One to lean on a wall or a roof's edge, with its upper end at `height`.
        """
    def __init__(self) -> None:
        ...
    @property
    def cage(self) -> bool:
        """
        Hoops round the climber's back, from 2.3 m up. Steel ladders only.
        """
    @cage.setter
    def cage(self, arg0: bool) -> None:
        ...
    @property
    def height(self) -> float:
        """
        Of the landing it leads up to; without rails, of its upper end.
        """
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lean(self) -> float:
        """
        Degrees from upright, the top away from the climber.
        """
    @lean.setter
    def lean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def painted(self) -> bool:
        """
        Or the metal's own surface.
        """
    @painted.setter
    def painted(self, arg0: bool) -> None:
        ...
    @property
    def pitch(self) -> float:
        """
        From rung to rung, or as near to it as divides the height evenly.
        """
    @pitch.setter
    def pitch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rails(self) -> bool:
        """
        Handrails go on for 1.1 m above the landing, far enough apart to walk between. Without them the ladder leads nowhere.
        """
    @rails.setter
    def rails(self, arg0: bool) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def standoff(self) -> float:
        """
        From the rungs back to the wall, spanned by brackets. 0: free of a wall.
        """
    @standoff.setter
    def standoff(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> float:
        """
        Clear, between the stiles.
        """
    @width.setter
    def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Layers:
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def disable(self, channel: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def disable_all(self) -> None:
        ...
    def enable(self, channel: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def enable_all(self) -> None:
        ...
    def is_enabled(self, channel: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def mask(self) -> int:
        ...
    def set(self, channel: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Membership of exactly this one channel.
        """
    def test(self, layers: Layers) -> bool:
        """
        True if the two masks share a channel.
        """
    def toggle(self, channel: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class LeafShape:
    """
    Members:
    
      Ovate
    
      Lobed
    
      Serrate
    
      Lanceolate
    """
    Lanceolate: typing.ClassVar[LeafShape]  # value = <LeafShape.Lanceolate: 3>
    Lobed: typing.ClassVar[LeafShape]  # value = <LeafShape.Lobed: 1>
    Ovate: typing.ClassVar[LeafShape]  # value = <LeafShape.Ovate: 0>
    Serrate: typing.ClassVar[LeafShape]  # value = <LeafShape.Serrate: 2>
    __members__: typing.ClassVar[dict[str, LeafShape]]  # value = {'Ovate': <LeafShape.Ovate: 0>, 'Lobed': <LeafShape.Lobed: 1>, 'Serrate': <LeafShape.Serrate: 2>, 'Lanceolate': <LeafShape.Lanceolate: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LeafStyle:
    """
    Members:
    
      Quad
    
      Cluster
    
      CrossQuad
    
      Blob
    
      Frond
    
      Blade
    
      Leaf
    
      Needle
    """
    Blade: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Blade: 5>
    Blob: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Blob: 3>
    Cluster: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Cluster: 1>
    CrossQuad: typing.ClassVar[LeafStyle]  # value = <LeafStyle.CrossQuad: 2>
    Frond: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Frond: 4>
    Leaf: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Leaf: 6>
    Needle: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Needle: 7>
    Quad: typing.ClassVar[LeafStyle]  # value = <LeafStyle.Quad: 0>
    __members__: typing.ClassVar[dict[str, LeafStyle]]  # value = {'Quad': <LeafStyle.Quad: 0>, 'Cluster': <LeafStyle.Cluster: 1>, 'CrossQuad': <LeafStyle.CrossQuad: 2>, 'Blob': <LeafStyle.Blob: 3>, 'Frond': <LeafStyle.Frond: 4>, 'Blade': <LeafStyle.Blade: 5>, 'Leaf': <LeafStyle.Leaf: 6>, 'Needle': <LeafStyle.Needle: 7>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LidarBeam:
    direction: Vector3
    origin: Vector3
    def __init__(self, origin: Vector3 = ..., direction: Vector3 = ...) -> None:
        ...
class LidarModel:
    """
    A spinning LIDAR's beam pattern: the beams' elevations and the azimuth sweep, for PathTracedLidarSensor(model) and LidarSensor. Conventions: azimuth 0 is the sensor's local -Z (forward) and positive azimuth turns toward local +X, i.e. clockwise seen from above; elevation > 0 is upward. The sweep is HALF-OPEN, [azimuth_min, azimuth_max): see azimuth_max. Presets: vlp16(), hdl32e(), os1_64(), os0_128().
    """
    @staticmethod
    def hdl32e() -> LidarModel:
        """
        Velodyne HDL-32E: 32 beams, -30.67..+10.67deg.
        """
    @staticmethod
    def os0_128() -> LidarModel:
        """
        Ouster OS0-128: 128 beams, +/-45deg elevation, 1024 columns/rev.
        """
    @staticmethod
    def os1_64() -> LidarModel:
        """
        Ouster OS1-64: 64 beams, +/-22.5deg elevation, 1024 columns/rev.
        """
    @staticmethod
    def vlp16() -> LidarModel:
        """
        Velodyne VLP-16: 16 beams, +/-15deg elevation.
        """
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def azimuth_max(self) -> float:
        """
        Where the sweep ends, degrees, EXCLUDED: columns run from azimuth_min in steps of azimuth_resolution up to but not including azimuth_max, so -180..180 at 0.5 deg is 720 columns with no doubled seam. For a grid that includes both ends (Gazebo's N samples over a sweep) use azimuth_resolution = sweep / (N - 1) and azimuth_max = azimuth_min + N * azimuth_resolution. Default 180.
        """
    @azimuth_max.setter
    def azimuth_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def azimuth_min(self) -> float:
        """
        Where the sweep starts, degrees: 0 = local -Z (forward), positive toward local +X (clockwise seen from above). Default -180.
        """
    @azimuth_min.setter
    def azimuth_min(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def azimuth_resolution(self) -> float:
        """
        Step between azimuth columns, degrees. The scan has round((azimuth_max - azimuth_min) / azimuth_resolution) columns.
        """
    @azimuth_resolution.setter
    def azimuth_resolution(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def elevation_angles(self) -> list[float]:
        """
        Beam elevations in degrees. A list COPY in both directions: assign the property to change it; appending to, or indexing into, what the getter returned changes nothing.
        """
    @elevation_angles.setter
    def elevation_angles(self, arg0: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
class LidarParams:
    def __init__(self) -> None:
        ...
    @property
    def atmospheric_extinction(self) -> float:
        ...
    @atmospheric_extinction.setter
    def atmospheric_extinction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def beam_divergence_mrad(self) -> float:
        ...
    @beam_divergence_mrad.setter
    def beam_divergence_mrad(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def detector_threshold(self) -> float:
        ...
    @detector_threshold.setter
    def detector_threshold(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def laser_power(self) -> float:
        ...
    @laser_power.setter
    def laser_power(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_range(self) -> float:
        ...
    @max_range.setter
    def max_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_returns(self) -> int:
        ...
    @max_returns.setter
    def max_returns(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def medium_albedo(self) -> float:
        ...
    @medium_albedo.setter
    def medium_albedo(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def medium_anisotropy(self) -> float:
        ...
    @medium_anisotropy.setter
    def medium_anisotropy(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def medium_extinction(self) -> float:
        ...
    @medium_extinction.setter
    def medium_extinction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def medium_surface_y(self) -> float:
        ...
    @medium_surface_y.setter
    def medium_surface_y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_range(self) -> float:
        ...
    @min_range.setter
    def min_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def optical_media(self) -> bool:
        """
        True (default) for light: the trace goes through the scene's fog and every ParticleField density volume. False for rays that are not light (a radar, a sonar): those media are skipped; the dedicated medium still applies.
        """
    @optical_media.setter
    def optical_media(self, arg0: bool) -> None:
        ...
    @property
    def paired_clean_trace(self) -> bool:
        """
        Trace every beam twice in one dispatch -- as-is, and with the ParticleField density medium off, same beams and RNG keys. The difference IS the degradation. PathTracedLidarSensor.scan() returns the clean leg under the 'clean' key.
        """
    @paired_clean_trace.setter
    def paired_clean_trace(self, arg0: bool) -> None:
        ...
    @property
    def reference_range(self) -> float:
        ...
    @reference_range.setter
    def reference_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def samples_per_beam(self) -> int:
        ...
    @samples_per_beam.setter
    def samples_per_beam(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class LidarReturn:
    normal: Vector3
    position: Vector3
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def distance(self) -> float:
        ...
    @distance.setter
    def distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def hit_instance_id(self) -> int:
        ...
    @hit_instance_id.setter
    def hit_instance_id(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def intensity(self) -> float:
        ...
    @intensity.setter
    def intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def return_kind(self) -> int:
        ...
    @return_kind.setter
    def return_kind(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def return_no(self) -> int:
        ...
    @return_no.setter
    def return_no(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class Light(Object3D):
    color: Color
    @property
    def intensity(self) -> float:
        ...
    @intensity.setter
    def intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class LightShadow:
    auto_update: bool
    needs_update: bool
    @property
    def bias(self) -> float:
        ...
    @bias.setter
    def bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def intensity(self) -> float:
        """
        How much light a fully shadowed receiver loses: 1 a hard shadow, 0 none.
        """
    @intensity.setter
    def intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def map_size(self) -> Vector2:
        """
        Shadow-map resolution in texels (Vector2, default 2048 x 2048). Set before the first render.
        """
    @map_size.setter
    def map_size(self, arg0: Vector2) -> None:
        ...
    @property
    def normal_bias(self) -> float:
        ...
    @normal_bias.setter
    def normal_bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def radius(self) -> float:
        """
        Penumbra width in shadow-map texels (PCF: a soft Vogel-disk filter; VSM: the blur).
        """
    @radius.setter
    def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Line(Object3D):
    cast_shadow: bool
    frustum_culled: bool
    layers: Layers
    matrix_auto_update: bool
    name: str
    position: Vector3
    quaternion: Quaternion
    receive_shadow: bool
    rotation: Euler
    scale: Vector3
    up: Vector3
    visible: bool
    def __init__(self, geometry: BufferGeometry = None, material: typing.Any = None) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def add(self, *args) -> None:
        """
        Add each object as a child. The scene keeps the C++ object, not the Python one: keep a reference of your own to an instance of a class you derived, or children, parent and a raycast give it back as the threepp class, without your attributes and methods.
        """
    def clear(self) -> None:
        ...
    def compute_line_distances(self) -> None:
        ...
    def get_object_by_name(self, name: str) -> Object3D:
        ...
    def get_user_data(self, key: str) -> typing.Any:
        ...
    def get_world_direction(self) -> Vector3:
        ...
    def get_world_position(self) -> Vector3:
        ...
    def get_world_quaternion(self) -> Quaternion:
        ...
    def get_world_scale(self) -> Vector3:
        ...
    def local_to_world(self, vector: Vector3) -> Vector3:
        ...
    @typing.overload
    def look_at(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def look_at(self, vector: Vector3) -> None:
        ...
    def remove(self, object: typing.Any) -> None:
        ...
    def remove_from_parent(self) -> None:
        ...
    def rotate_on_axis(self, axis: Vector3, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_x(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_y(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_z(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_user_data(self, key: str, value: str) -> None:
        ...
    def translate_x(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_y(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_z(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def traverse(self, callback: collections.abc.Callable[[typing.Any], None]) -> None:
        ...
    def update_matrix(self) -> None:
        ...
    def update_matrix_world(self, force: bool = False) -> None:
        ...
    def world_to_local(self, vector: Vector3) -> Vector3:
        ...
    @property
    def children(self) -> list[Object3D]:
        ...
    @property
    def geometry(self) -> BufferGeometry:
        ...
    @property
    def id(self) -> int:
        ...
    @property
    def material(self) -> Material | None:
        ...
    @property
    def matrix_world(self) -> Matrix4:
        ...
    @property
    def parent(self) -> Object3D:
        ...
    @property
    def ray_cast_shadow(self) -> bool | None:
        """
        Vulkan ray-traced shadow override: True casts (also for geometry under a Camera, which casts no ray shadow by default), False never casts (still seen by reflections), None keeps the default. Read off the mesh, else its nearest ancestor that sets one. None by default.
        """
    @ray_cast_shadow.setter
    def ray_cast_shadow(self, arg1: bool | None) -> None:
        ...
    @property
    def ray_shadow_distance(self) -> float:
        """
        Vulkan ray-traced shadow level of detail: each instance whose bounds lie wholly farther than this many metres from the eye is left out of the shadow and GI rays (sun, soft sun, translucency, fog shafts, GI and probe rays; reflections still see it), so a dense far forest stops costing every shadow ray its triangles. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_distance.setter
    def ray_shadow_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_from(self) -> float:
        """
        The reverse of ray_shadow_distance, for a far shadow proxy such as impostor cards: an instance whose bounds reach nearer than this many metres casts no ray-traced shadow, and one wholly beyond it casts even while its LOD fade (InstancedMesh.set_fades) hides it from the raster. Set it to the detailed mesh's ray_shadow_distance so each tree casts from exactly one of the two. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_from.setter
    def ray_shadow_from(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_stand_in(self) -> bool:
        """
        For the last level of detail that is a model, where a flat picture (a transparent material, which casts no shadow) is drawn in its place farther off. True: an instance that its LOD fade (Mesh.set_fade, InstancedMesh.set_fades) takes out goes on casting its Vulkan ray-traced shadow, so the light on the ground stays as it was where the levels change hands. The picture is not darkened by the model it stands for, and no reflection shows the model. Fade 0 is out; fade 0 with the complement set has yet to come in and casts nothing. Read off the mesh, else its nearest ancestor that sets one. False by default.
        """
    @ray_shadow_stand_in.setter
    def ray_shadow_stand_in(self, arg1: bool) -> None:
        ...
    @property
    def render_order(self) -> int:
        ...
    @render_order.setter
    def render_order(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def resident(self) -> bool:
        """
        Vulkan renderer hint for a mesh that waits hidden to be shown (a brake light, a muzzle flash): it gets its renderer entries (geometry upload, BLAS, TLAS instance), hidden, from the first render that sees it, so its first show (visible or material.visible True) costs what any later toggle costs instead of a structural scene rebuild. A mesh that has been drawn keeps its entries while hidden anyway; this is for one hidden before it was ever drawn. The price is paid up front, so set it only on meshes that will be shown. Set on a hidden mesh after it was rendered, the next render builds its entries; clearing it keeps the entries a mesh has. False by default; checked on the mesh itself, not inherited; no effect on overlays, particle billboards, ParticleFields or LOD levels.
        """
    @resident.setter
    def resident(self, arg0: bool) -> None:
        ...
    @property
    def uuid(self) -> str:
        ...
class LineBasicMaterial(Material):
    alpha_hash: bool
    blending: Blending
    color: Color
    color_write: bool
    depth_test: bool
    depth_write: bool
    fog: bool
    force_single_pass: bool
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., fog: bool = ..., force_single_pass: bool = ..., linewidth: typing.SupportsFloat | typing.SupportsIndex = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., side: Side = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def linewidth(self) -> float:
        ...
    @linewidth.setter
    def linewidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class LineCurve(Curve2):
    v1: Vector2
    v2: Vector2
    def __init__(self, v1: Vector2, v2: Vector2) -> None:
        ...
    def __repr__(self) -> str:
        ...
class LineCurve3(Curve3):
    v1: Vector3
    v2: Vector3
    def __init__(self, v1: Vector3, v2: Vector3) -> None:
        ...
    def __repr__(self) -> str:
        ...
class LineSegments(Line):
    def __init__(self, geometry: BufferGeometry = None, material: typing.Any = None) -> None:
        ...
class LoadKind:
    """
    What stands on a pallet.
    
    Members:
    
      Empty
    
      Cartons
    
      Crates
    
      Sacks
    
      EmptyPallets
    """
    Cartons: typing.ClassVar[LoadKind]  # value = <LoadKind.Cartons: 1>
    Crates: typing.ClassVar[LoadKind]  # value = <LoadKind.Crates: 2>
    Empty: typing.ClassVar[LoadKind]  # value = <LoadKind.Empty: 0>
    EmptyPallets: typing.ClassVar[LoadKind]  # value = <LoadKind.EmptyPallets: 4>
    Sacks: typing.ClassVar[LoadKind]  # value = <LoadKind.Sacks: 3>
    __members__: typing.ClassVar[dict[str, LoadKind]]  # value = {'Empty': <LoadKind.Empty: 0>, 'Cartons': <LoadKind.Cartons: 1>, 'Crates': <LoadKind.Crates: 2>, 'Sacks': <LoadKind.Sacks: 3>, 'EmptyPallets': <LoadKind.EmptyPallets: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LogLevel:
    """
    Severity of a threepp log message, and the threshold of a category.
    
    Members:
    
      Trace
    
      Debug
    
      Info
    
      Warn
    
      Error
    
      Off
    """
    Debug: typing.ClassVar[LogLevel]  # value = <LogLevel.Debug: 1>
    Error: typing.ClassVar[LogLevel]  # value = <LogLevel.Error: 4>
    Info: typing.ClassVar[LogLevel]  # value = <LogLevel.Info: 2>
    Off: typing.ClassVar[LogLevel]  # value = <LogLevel.Off: 5>
    Trace: typing.ClassVar[LogLevel]  # value = <LogLevel.Trace: 0>
    Warn: typing.ClassVar[LogLevel]  # value = <LogLevel.Warn: 3>
    __members__: typing.ClassVar[dict[str, LogLevel]]  # value = {'Trace': <LogLevel.Trace: 0>, 'Debug': <LogLevel.Debug: 1>, 'Info': <LogLevel.Info: 2>, 'Warn': <LogLevel.Warn: 3>, 'Error': <LogLevel.Error: 4>, 'Off': <LogLevel.Off: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class LogRecord:
    """
    One captured log message.
    """
    def __repr__(self) -> str:
        ...
    @property
    def category(self) -> str:
        """
        Dotted source name, e.g. 'vulkan.overlay'.
        """
    @property
    def frame(self) -> int:
        """
        Renderer frame number when it was logged.
        """
    @property
    def level(self) -> LogLevel:
        ...
    @property
    def message(self) -> str:
        ...
class Loop:
    """
    Looping mode for an AnimationAction.
    
    Members:
    
      ONCE
    
      REPEAT
    
      PING_PONG
    """
    ONCE: typing.ClassVar[Loop]  # value = <Loop.ONCE: 2200>
    PING_PONG: typing.ClassVar[Loop]  # value = <Loop.PING_PONG: 2202>
    REPEAT: typing.ClassVar[Loop]  # value = <Loop.REPEAT: 2201>
    __members__: typing.ClassVar[dict[str, Loop]]  # value = {'ONCE': <Loop.ONCE: 2200>, 'REPEAT': <Loop.REPEAT: 2201>, 'PING_PONG': <Loop.PING_PONG: 2202>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Mapping:
    """
    Members:
    
      UV
    
      CubeReflection
    
      CubeRefraction
    
      EquirectangularReflection
    
      EquirectangularRefraction
    """
    CubeReflection: typing.ClassVar[Mapping]  # value = <Mapping.CubeReflection: 301>
    CubeRefraction: typing.ClassVar[Mapping]  # value = <Mapping.CubeRefraction: 302>
    EquirectangularReflection: typing.ClassVar[Mapping]  # value = <Mapping.EquirectangularReflection: 303>
    EquirectangularRefraction: typing.ClassVar[Mapping]  # value = <Mapping.EquirectangularRefraction: 304>
    UV: typing.ClassVar[Mapping]  # value = <Mapping.UV: 300>
    __members__: typing.ClassVar[dict[str, Mapping]]  # value = {'UV': <Mapping.UV: 300>, 'CubeReflection': <Mapping.CubeReflection: 301>, 'CubeRefraction': <Mapping.CubeRefraction: 302>, 'EquirectangularReflection': <Mapping.EquirectangularReflection: 303>, 'EquirectangularRefraction': <Mapping.EquirectangularRefraction: 304>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class MarineRadar(Object3D, Sensor):
    """
    A rotating marine navigation radar on the ray tracer: the radar equation per ray (NRL sea clutter on the rendered waves, per-material RCS, two-ray multipath over the sea, rain volume echoes and attenuation), coherent range profiles through the pulse's matched filter, the antenna's two-way azimuth pattern across slots, kTBF noise, and the operator's gain / sea / rain controls. `image` holds the last revolution.
    
    The node turns about local +Y (clockwise from above), bearing 0 = local -Z (the bow). Drive its sim clock (set_sim_time) and call update(renderer) once per frame after render().
    """
    params: LidarParams
    def __init__(self, model: MarineRadarModel = ...) -> None:
        ...
    def rebuild(self) -> None:
        ...
    def update(self, renderer: VulkanRenderer) -> int:
        """
        Collect, form the swept spokes, fire the next slots. Returns spokes formed.
        """
    @property
    def antenna_bearing_deg(self) -> float:
        ...
    @property
    def heading_deg(self) -> float:
        ...
    @property
    def image(self) -> RadarPolarImage:
        ...
    @property
    def materials(self) -> RadarMaterials:
        """
        RadarMaterials; mutate in place.
        """
    @materials.setter
    def materials(self, arg0: RadarMaterials) -> None:
        ...
    @property
    def max_slots_per_batch(self) -> int:
        ...
    @max_slots_per_batch.setter
    def max_slots_per_batch(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def model(self) -> MarineRadarModel:
        """
        MarineRadarModel; mutate in place. Geometry: a new range scale (range_bins, min_range, max_range) rebuilds at the next update(); the rest takes rebuild().
        """
    @model.setter
    def model(self, arg0: MarineRadarModel) -> None:
        ...
    @property
    def rays_per_slot(self) -> int:
        ...
    @property
    def weather(self) -> Weather:
        """
        The scene's shared Weather: assign the one the ocean is set from. The radar keeps the object, not a copy, and reads it on every update(): its wind, fetch and swell give the sea state, its rain cells the rain.
        """
    @weather.setter
    def weather(self, arg0: Weather) -> None:
        ...
class MarineRadarModel:
    """
    A rotating marine radar: transmitter, antenna (geometry baked at rebuild), receiver and the operator's controls. The sea state and the rain come from MarineRadar.weather.
    """
    horizontal_taper: ArrayTaper
    multipath: bool
    polarization: RadarPolarization
    @staticmethod
    def open_array_4ft() -> MarineRadarModel:
        """
        4 ft open array, 4 kW: 1.8 x 22 deg.
        """
    @staticmethod
    def open_array_6ft() -> MarineRadarModel:
        """
        6 ft open array, 12 kW: 1.2 x 22 deg.
        """
    @staticmethod
    def radome_24in() -> MarineRadarModel:
        """
        24 in radome, 4 kW: 3.9 x 25 deg.
        """
    def __init__(self) -> None:
        ...
    @property
    def above_horizon_share(self) -> float:
        """
        Share of the elevation samples just above the horizon (masts, reflectors).
        """
    @above_horizon_share.setter
    def above_horizon_share(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def antenna_efficiency(self) -> float:
        ...
    @antenna_efficiency.setter
    def antenna_efficiency(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def antenna_gain(self) -> float:
        ...
    @property
    def azimuth_samples(self) -> int:
        ...
    @azimuth_samples.setter
    def azimuth_samples(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def dynamic_range_db(self) -> float:
        ...
    @dynamic_range_db.setter
    def dynamic_range_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def elevation_samples(self) -> int:
        ...
    @elevation_samples.setter
    def elevation_samples(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def frequency(self) -> float:
        ...
    @frequency.setter
    def frequency(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain_db(self) -> float:
        ...
    @gain_db.setter
    def gain_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def horizon_share(self) -> float:
        ...
    @horizon_share.setter
    def horizon_share(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def horizontal_beamwidth(self) -> float:
        ...
    @horizontal_beamwidth.setter
    def horizontal_beamwidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def housing_range(self) -> float:
        """
        Where the trace starts (the radome); the blind zone still occludes.
        """
    @housing_range.setter
    def housing_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_range(self) -> float:
        """
        (geometry) m; a new value rebuilds at the next update().
        """
    @max_range.setter
    def max_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_range(self) -> float:
        """
        (geometry) The blind zone, m; a new value rebuilds at the next update().
        """
    @min_range.setter
    def min_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def noise_figure_db(self) -> float:
        ...
    @noise_figure_db.setter
    def noise_figure_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pattern_span_beamwidths(self) -> float:
        ...
    @pattern_span_beamwidths.setter
    def pattern_span_beamwidths(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def peak_power_w(self) -> float:
        ...
    @peak_power_w.setter
    def peak_power_w(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pulse_length(self) -> float:
        """
        s
        """
    @pulse_length.setter
    def pulse_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rain_clutter(self) -> float:
        """
        FTC 0..1
        """
    @rain_clutter.setter
    def rain_clutter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def range_bins(self) -> int:
        """
        (geometry) A new value rebuilds at the next update().
        """
    @range_bins.setter
    def range_bins(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def revolution_period(self) -> float:
        ...
    @property
    def rpm(self) -> float:
        ...
    @rpm.setter
    def rpm(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sea_clutter_db(self) -> float:
        """
        STC depth at min range
        """
    @sea_clutter_db.setter
    def sea_clutter_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sea_level(self) -> float:
        ...
    @sea_level.setter
    def sea_level(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def spokes(self) -> int:
        ...
    @spokes.setter
    def spokes(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stc_range(self) -> float:
        ...
    @stc_range.setter
    def stc_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def system_loss_db(self) -> float:
        ...
    @system_loss_db.setter
    def system_loss_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def threshold_db(self) -> float:
        ...
    @threshold_db.setter
    def threshold_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def vertical_beamwidth(self) -> float:
        ...
    @vertical_beamwidth.setter
    def vertical_beamwidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wavelength(self) -> float:
        ...
class Massif:
    """
    A big peak placed on purpose: a Gaussian bump (radius = sigma) shaped by the ranges' own noise, so it reads as part of them.
    """
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, z: typing.SupportsFloat | typing.SupportsIndex = 0.0, radius: typing.SupportsFloat | typing.SupportsIndex = 1600.0, height: typing.SupportsFloat | typing.SupportsIndex = 1100.0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def centre(self) -> Vector2:
        """
        World (x, z) of the peak (m), as a Vector2.
        """
    @centre.setter
    def centre(self, arg0: Vector2) -> None:
        ...
    @property
    def height(self) -> float:
        """
        Added at the centre (m).
        """
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def radius(self) -> float:
        """
        Gaussian sigma (m).
        """
    @radius.setter
    def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Material:
    alpha_hash: bool
    blending: Blending
    depth_test: bool
    depth_write: bool
    fog: bool
    force_single_pass: bool
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Matrix3:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: Matrix3) -> bool:
        ...
    def __init__(self) -> None:
        ...
    def determinant(self) -> float:
        ...
    def elements(self) -> list[float]:
        ...
    def identity(self) -> Matrix3:
        ...
    def invert(self) -> Matrix3:
        ...
    def to_numpy(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def transpose(self) -> Matrix3:
        ...
class Matrix4:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: Matrix4) -> bool:
        ...
    def __init__(self) -> None:
        ...
    def compose(self, position: Vector3, quaternion: Quaternion, scale: Vector3) -> Matrix4:
        ...
    def copy(self, m: Matrix4) -> Matrix4:
        ...
    def determinant(self) -> float:
        ...
    def elements(self) -> list[float]:
        ...
    def identity(self) -> Matrix4:
        ...
    def invert(self) -> Matrix4:
        ...
    def make_rotation_x(self, theta: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def make_rotation_y(self, theta: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def make_rotation_z(self, theta: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def make_scale(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def make_translation(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def multiply(self, m: Matrix4) -> Matrix4:
        ...
    def premultiply(self, m: Matrix4) -> Matrix4:
        ...
    def set(self, n11: typing.SupportsFloat | typing.SupportsIndex, n12: typing.SupportsFloat | typing.SupportsIndex, n13: typing.SupportsFloat | typing.SupportsIndex, n14: typing.SupportsFloat | typing.SupportsIndex, n21: typing.SupportsFloat | typing.SupportsIndex, n22: typing.SupportsFloat | typing.SupportsIndex, n23: typing.SupportsFloat | typing.SupportsIndex, n24: typing.SupportsFloat | typing.SupportsIndex, n31: typing.SupportsFloat | typing.SupportsIndex, n32: typing.SupportsFloat | typing.SupportsIndex, n33: typing.SupportsFloat | typing.SupportsIndex, n34: typing.SupportsFloat | typing.SupportsIndex, n41: typing.SupportsFloat | typing.SupportsIndex, n42: typing.SupportsFloat | typing.SupportsIndex, n43: typing.SupportsFloat | typing.SupportsIndex, n44: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def set_position(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> Matrix4:
        ...
    def to_numpy(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def transpose(self) -> Matrix4:
        ...
class Mesh(Object3D):
    cast_shadow: bool
    frustum_culled: bool
    layers: Layers
    matrix_auto_update: bool
    name: str
    position: Vector3
    quaternion: Quaternion
    receive_shadow: bool
    rotation: Euler
    scale: Vector3
    up: Vector3
    visible: bool
    def __init__(self, geometry: BufferGeometry = None, material: typing.Any = None) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def add(self, *args) -> None:
        """
        Add each object as a child. The scene keeps the C++ object, not the Python one: keep a reference of your own to an instance of a class you derived, or children, parent and a raycast give it back as the threepp class, without your attributes and methods.
        """
    def clear(self) -> None:
        ...
    def get_object_by_name(self, name: str) -> Object3D:
        ...
    def get_user_data(self, key: str) -> typing.Any:
        ...
    def get_world_direction(self) -> Vector3:
        ...
    def get_world_position(self) -> Vector3:
        ...
    def get_world_quaternion(self) -> Quaternion:
        ...
    def get_world_scale(self) -> Vector3:
        ...
    def local_to_world(self, vector: Vector3) -> Vector3:
        ...
    @typing.overload
    def look_at(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def look_at(self, vector: Vector3) -> None:
        ...
    def remove(self, object: typing.Any) -> None:
        ...
    def remove_from_parent(self) -> None:
        ...
    def rotate_on_axis(self, axis: Vector3, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_x(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_y(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_z(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_fade(self, fade: typing.SupportsFloat | typing.SupportsIndex, complement: bool = False) -> None:
        """
        Dithered LOD crossfade (Vulkan): draw this share of the mesh's pixels, 1 = all (the default), 0 = none, through a per-frame screen-space dither the temporal resolve blends. Crossfade two levels with fade f on the outgoing one and fade 1 - f, complement=True, on the incoming one: together they cover every pixel exactly once. Shadows and rays see one of the pair (the plain side while its fade >= 0.5). On an InstancedMesh this applies to every instance until set_fade_at / set_fades.
        """
    def set_geometry(self, geometry: BufferGeometry) -> None:
        ...
    def set_material(self, material: typing.Any) -> None:
        ...
    def set_user_data(self, key: str, value: str) -> None:
        ...
    def translate_x(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_y(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_z(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def traverse(self, callback: collections.abc.Callable[[typing.Any], None]) -> None:
        ...
    def update_matrix(self) -> None:
        ...
    def update_matrix_world(self, force: bool = False) -> None:
        ...
    def world_to_local(self, vector: Vector3) -> Vector3:
        ...
    @property
    def children(self) -> list[Object3D]:
        ...
    @property
    def fade(self) -> float:
        """
        The fade set_fade gave (1 = fully drawn).
        """
    @property
    def fade_complement(self) -> bool:
        """
        Whether set_fade picked the complementary dither pattern.
        """
    @property
    def geometry(self) -> BufferGeometry:
        ...
    @property
    def id(self) -> int:
        ...
    @property
    def material(self) -> Material | None:
        ...
    @property
    def matrix_world(self) -> Matrix4:
        ...
    @property
    def parent(self) -> Object3D:
        ...
    @property
    def ray_cast_shadow(self) -> bool | None:
        """
        Vulkan ray-traced shadow override: True casts (also for geometry under a Camera, which casts no ray shadow by default), False never casts (still seen by reflections), None keeps the default. Read off the mesh, else its nearest ancestor that sets one. None by default.
        """
    @ray_cast_shadow.setter
    def ray_cast_shadow(self, arg1: bool | None) -> None:
        ...
    @property
    def ray_shadow_distance(self) -> float:
        """
        Vulkan ray-traced shadow level of detail: each instance whose bounds lie wholly farther than this many metres from the eye is left out of the shadow and GI rays (sun, soft sun, translucency, fog shafts, GI and probe rays; reflections still see it), so a dense far forest stops costing every shadow ray its triangles. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_distance.setter
    def ray_shadow_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_from(self) -> float:
        """
        The reverse of ray_shadow_distance, for a far shadow proxy such as impostor cards: an instance whose bounds reach nearer than this many metres casts no ray-traced shadow, and one wholly beyond it casts even while its LOD fade (InstancedMesh.set_fades) hides it from the raster. Set it to the detailed mesh's ray_shadow_distance so each tree casts from exactly one of the two. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_from.setter
    def ray_shadow_from(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_stand_in(self) -> bool:
        """
        For the last level of detail that is a model, where a flat picture (a transparent material, which casts no shadow) is drawn in its place farther off. True: an instance that its LOD fade (Mesh.set_fade, InstancedMesh.set_fades) takes out goes on casting its Vulkan ray-traced shadow, so the light on the ground stays as it was where the levels change hands. The picture is not darkened by the model it stands for, and no reflection shows the model. Fade 0 is out; fade 0 with the complement set has yet to come in and casts nothing. Read off the mesh, else its nearest ancestor that sets one. False by default.
        """
    @ray_shadow_stand_in.setter
    def ray_shadow_stand_in(self, arg1: bool) -> None:
        ...
    @property
    def render_order(self) -> int:
        ...
    @render_order.setter
    def render_order(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def resident(self) -> bool:
        """
        Vulkan renderer hint for a mesh that waits hidden to be shown (a brake light, a muzzle flash): it gets its renderer entries (geometry upload, BLAS, TLAS instance), hidden, from the first render that sees it, so its first show (visible or material.visible True) costs what any later toggle costs instead of a structural scene rebuild. A mesh that has been drawn keeps its entries while hidden anyway; this is for one hidden before it was ever drawn. The price is paid up front, so set it only on meshes that will be shown. Set on a hidden mesh after it was rendered, the next render builds its entries; clearing it keeps the entries a mesh has. False by default; checked on the mesh itself, not inherited; no effect on overlays, particle billboards, ParticleFields or LOD levels.
        """
    @resident.setter
    def resident(self, arg0: bool) -> None:
        ...
    @property
    def uuid(self) -> str:
        ...
class MeshBasicMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    ao_map: Texture
    blending: Blending
    color: Color
    color_write: bool
    combine: CombineOperation
    depth_test: bool
    depth_write: bool
    env_map: Texture
    fog: bool
    force_single_pass: bool
    map: Texture
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    specular_map: Texture
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    wireframe: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., ao_map: Texture = ..., blending: Blending = ..., color: Color | int | str = ..., color_write: bool = ..., combine: CombineOperation = ..., depth_test: bool = ..., depth_write: bool = ..., env_map: Texture = ..., fog: bool = ..., force_single_pass: bool = ..., map: Texture = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., reflectivity: typing.SupportsFloat | typing.SupportsIndex = ..., refraction_ratio: typing.SupportsFloat | typing.SupportsIndex = ..., side: Side = ..., specular_map: Texture = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ..., wireframe_linewidth: typing.SupportsFloat | typing.SupportsIndex = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def reflectivity(self) -> float:
        ...
    @reflectivity.setter
    def reflectivity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def refraction_ratio(self) -> float:
        ...
    @refraction_ratio.setter
    def refraction_ratio(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def wireframe_linewidth(self) -> float:
        ...
    @wireframe_linewidth.setter
    def wireframe_linewidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class MeshDepthMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    blending: Blending
    color_write: bool
    depth_packing: DepthPacking
    depth_test: bool
    depth_write: bool
    displacement_map: Texture
    fog: bool
    force_single_pass: bool
    map: Texture
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    wireframe: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., color_write: bool = ..., depth_packing: DepthPacking = ..., depth_test: bool = ..., depth_write: bool = ..., displacement_bias: typing.SupportsFloat | typing.SupportsIndex = ..., displacement_map: Texture = ..., displacement_scale: typing.SupportsFloat | typing.SupportsIndex = ..., fog: bool = ..., force_single_pass: bool = ..., map: Texture = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., side: Side = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ..., wireframe_linewidth: typing.SupportsFloat | typing.SupportsIndex = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def displacement_bias(self) -> float:
        ...
    @displacement_bias.setter
    def displacement_bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def displacement_scale(self) -> float:
        ...
    @displacement_scale.setter
    def displacement_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def wireframe_linewidth(self) -> float:
        ...
    @wireframe_linewidth.setter
    def wireframe_linewidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class MeshLambertMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    ao_map: Texture
    blending: Blending
    color: Color
    color_write: bool
    depth_test: bool
    depth_write: bool
    emissive: Color
    emissive_map: Texture
    env_map: Texture
    fog: bool
    force_single_pass: bool
    map: Texture
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    wireframe: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., ao_map: Texture = ..., blending: Blending = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., emissive: Color | int | str = ..., emissive_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., emissive_map: Texture = ..., env_map: Texture = ..., fog: bool = ..., force_single_pass: bool = ..., map: Texture = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., reflectivity: typing.SupportsFloat | typing.SupportsIndex = ..., side: Side = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def emissive_intensity(self) -> float:
        ...
    @emissive_intensity.setter
    def emissive_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def reflectivity(self) -> float:
        ...
    @reflectivity.setter
    def reflectivity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class MeshNormalMaterial(Material):
    alpha_hash: bool
    blending: Blending
    bump_map: Texture
    color_write: bool
    depth_test: bool
    depth_write: bool
    displacement_map: Texture
    flat_shading: bool
    fog: bool
    force_single_pass: bool
    name: str
    normal_map: Texture
    normal_scale: Vector2
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    wireframe: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., bump_map: Texture = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., displacement_bias: typing.SupportsFloat | typing.SupportsIndex = ..., displacement_map: Texture = ..., displacement_scale: typing.SupportsFloat | typing.SupportsIndex = ..., flat_shading: bool = ..., fog: bool = ..., force_single_pass: bool = ..., name: str = ..., normal_map: Texture = ..., normal_scale: Vector2 = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., side: Side = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def displacement_bias(self) -> float:
        ...
    @displacement_bias.setter
    def displacement_bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def displacement_scale(self) -> float:
        ...
    @displacement_scale.setter
    def displacement_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class MeshPhongMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    ao_map: Texture
    blending: Blending
    bump_map: Texture
    color: Color
    color_write: bool
    combine: CombineOperation
    depth_test: bool
    depth_write: bool
    emissive: Color
    emissive_map: Texture
    env_map: Texture
    flat_shading: bool
    fog: bool
    force_single_pass: bool
    map: Texture
    name: str
    normal_map: Texture
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    specular: Color
    specular_map: Texture
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    wireframe: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., ao_map: Texture = ..., blending: Blending = ..., bump_map: Texture = ..., color: Color | int | str = ..., color_write: bool = ..., combine: CombineOperation = ..., depth_test: bool = ..., depth_write: bool = ..., emissive: Color | int | str = ..., emissive_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., emissive_map: Texture = ..., env_map: Texture = ..., flat_shading: bool = ..., fog: bool = ..., force_single_pass: bool = ..., map: Texture = ..., name: str = ..., normal_map: Texture = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., reflectivity: typing.SupportsFloat | typing.SupportsIndex = ..., shininess: typing.SupportsFloat | typing.SupportsIndex = ..., side: Side = ..., specular: Color | int | str = ..., specular_map: Texture = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def emissive_intensity(self) -> float:
        ...
    @emissive_intensity.setter
    def emissive_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def reflectivity(self) -> float:
        ...
    @reflectivity.setter
    def reflectivity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def shininess(self) -> float:
        ...
    @shininess.setter
    def shininess(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class MeshPhysicalMaterial(MeshStandardMaterial):
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., ao_map: Texture = ..., ao_map_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., attenuation_color: Color | int | str = ..., attenuation_distance: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., bump_map: Texture = ..., clearcoat: typing.SupportsFloat | typing.SupportsIndex = ..., clearcoat_roughness: typing.SupportsFloat | typing.SupportsIndex = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., detail_map: Texture = ..., detail_normal_map: Texture = ..., detail_normal_scale: typing.SupportsFloat | typing.SupportsIndex = ..., detail_repeat: typing.SupportsFloat | typing.SupportsIndex = ..., detail_rough_strength: typing.SupportsFloat | typing.SupportsIndex = ..., detail_strength: typing.SupportsFloat | typing.SupportsIndex = ..., dispersion: typing.SupportsFloat | typing.SupportsIndex = ..., displacement_bias: typing.SupportsFloat | typing.SupportsIndex = ..., displacement_map: Texture = ..., displacement_scale: typing.SupportsFloat | typing.SupportsIndex = ..., emissive: Color | int | str = ..., emissive_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., emissive_map: Texture = ..., env_map: Texture = ..., env_map_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., flat_shading: bool = ..., flow: typing.SupportsFloat | typing.SupportsIndex = ..., flow_foam: typing.SupportsFloat | typing.SupportsIndex = ..., flow_foam_albedo: typing.SupportsFloat | typing.SupportsIndex = ..., flow_period: typing.SupportsFloat | typing.SupportsIndex = ..., flow_tile: typing.SupportsFloat | typing.SupportsIndex = ..., flow_time: typing.SupportsFloat | typing.SupportsIndex = ..., fog: bool = ..., force_single_pass: bool = ..., hair: typing.SupportsFloat | typing.SupportsIndex = ..., ior: typing.SupportsFloat | typing.SupportsIndex = ..., iridescence: typing.SupportsFloat | typing.SupportsIndex = ..., iridescence_ior: typing.SupportsFloat | typing.SupportsIndex = ..., iridescence_thickness_nm: typing.SupportsFloat | typing.SupportsIndex = ..., map: Texture = ..., metalness: typing.SupportsFloat | typing.SupportsIndex = ..., metalness_map: Texture = ..., name: str = ..., normal_map: Texture = ..., normal_scale: Vector2 = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., planar_reflection: Texture = ..., planar_reflection_distortion: typing.SupportsFloat | typing.SupportsIndex = ..., planar_reflection_matrix: Matrix4 = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., ripples: typing.SupportsFloat | typing.SupportsIndex = ..., roughness: typing.SupportsFloat | typing.SupportsIndex = ..., roughness_map: Texture = ..., scatter_color: Color | int | str = ..., scatter_distance: typing.SupportsFloat | typing.SupportsIndex = ..., sheen_color: Color | int | str = ..., sheen_roughness: typing.SupportsFloat | typing.SupportsIndex = ..., side: Side = ..., skin: typing.SupportsFloat | typing.SupportsIndex = ..., skin_scatter: typing.SupportsFloat | typing.SupportsIndex = ..., specular_color: Color | int | str = ..., specular_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., terrain_band_normal_scale: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_band_rough_strength: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_band_strength: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_far_end: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_far_start: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_height_blend: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_normal_map: Texture = ..., terrain_weight_map: Texture = ..., thickness: typing.SupportsFloat | typing.SupportsIndex = ..., tone_mapped: bool = ..., translucency: typing.SupportsFloat | typing.SupportsIndex = ..., translucency_color: Color | int | str = ..., transmission: typing.SupportsFloat | typing.SupportsIndex = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ..., wireframe_linewidth: typing.SupportsFloat | typing.SupportsIndex = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    @property
    def attenuation_color(self) -> Color:
        """
        Beer-Lambert tint per attenuation_distance of travel — the water colour lever.
        """
    @attenuation_color.setter
    def attenuation_color(self, arg0: Color) -> None:
        ...
    @property
    def attenuation_distance(self) -> float:
        """
        Distance (m) over which attenuation_color is applied once; smaller = murkier.
        """
    @attenuation_distance.setter
    def attenuation_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def clearcoat(self) -> float:
        ...
    @clearcoat.setter
    def clearcoat(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def clearcoat_roughness(self) -> float:
        ...
    @clearcoat_roughness.setter
    def clearcoat_roughness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def dispersion(self) -> float:
        ...
    @dispersion.setter
    def dispersion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ior(self) -> float:
        ...
    @ior.setter
    def ior(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def iridescence(self) -> float:
        ...
    @iridescence.setter
    def iridescence(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def iridescence_ior(self) -> float:
        ...
    @iridescence_ior.setter
    def iridescence_ior(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def iridescence_thickness_nm(self) -> float:
        ...
    @iridescence_thickness_nm.setter
    def iridescence_thickness_nm(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def planar_reflection(self) -> Texture:
        """
        The mirror texture (tp.PlanarReflection.texture), or None. GLRenderer only.
        """
    @planar_reflection.setter
    def planar_reflection(self, arg0: Texture) -> None:
        ...
    @property
    def planar_reflection_distortion(self) -> float:
        """
        Metres the lookup moves per unit tilt of the shading normal off the surface: how much the normal map breaks the mirror up. Default 2.
        """
    @planar_reflection_distortion.setter
    def planar_reflection_distortion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def planar_reflection_matrix(self) -> Matrix4:
        """
        World position -> the mirror's texture coordinates (tp.PlanarReflection.texture_matrix, or set both with its apply()).
        """
    @planar_reflection_matrix.setter
    def planar_reflection_matrix(self, arg0: Matrix4) -> None:
        ...
    @property
    def scatter_color(self) -> Color:
        """
        Single-scattering albedo weight per channel — what the medium puts BACK into the ray. Inert unless scatter_distance > 0.
        """
    @scatter_color.setter
    def scatter_color(self, arg0: Color) -> None:
        ...
    @property
    def scatter_distance(self) -> float:
        """
        Scattering mean free path (m), i.e. 1/sigma_s. 0 (default) = no in-scatter and the pure-absorption water body, bit-identical to before this field existed. Read by the Vulkan deferred water body only.
        """
    @scatter_distance.setter
    def scatter_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sheen_color(self) -> Color:
        """
        Sheen tint (KHR_materials_sheen), default black.
        """
    @sheen_color.setter
    def sheen_color(self, arg0: Color) -> None:
        ...
    @property
    def sheen_roughness(self) -> float:
        """
        Sheen roughness in [0, 1] (default 0).
        """
    @sheen_roughness.setter
    def sheen_roughness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def specular_color(self) -> Color:
        """
        Tints dielectric F0; applied together with specular_intensity.
        """
    @specular_color.setter
    def specular_color(self, arg0: Color) -> None:
        ...
    @property
    def specular_intensity(self) -> float:
        """
        Scales dielectric F0 linearly; 0 kills the specular lobe (direct and environment) entirely. Default 1.
        """
    @specular_intensity.setter
    def specular_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def thickness(self) -> float:
        """
        Thickness of the volume under a transmissive surface (three.js / glTF). 0 (default) = thin-walled: a sheet such as a window, seen straight through. > 0 = the mesh bounds a volume (a glass ball, a bottle): refracted in and out; GL offsets and absorbs over this distance, the ray tracers use the mesh. On an Ocean it is the water body's proxy depth (attenuation_color^(2*thickness/attenuation_distance)).
        """
    @thickness.setter
    def thickness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def transmission(self) -> float:
        """
        0 = opaque, 1 = fully transmissive (water/glass).
        """
    @transmission.setter
    def transmission(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class MeshStandardMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    ao_map: Texture
    blending: Blending
    bump_map: Texture
    color: Color
    color_write: bool
    depth_test: bool
    depth_write: bool
    emissive: Color
    emissive_map: Texture
    env_map: Texture
    flat_shading: bool
    fog: bool
    force_single_pass: bool
    map: Texture
    metalness_map: Texture
    name: str
    normal_map: Texture
    normal_scale: Vector2
    polygon_offset: bool
    premultiplied_alpha: bool
    roughness_map: Texture
    side: Side
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    translucency_color: Color
    transparent: bool
    vertex_colors: bool
    visible: bool
    wireframe: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., ao_map: Texture = ..., ao_map_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., bump_map: Texture = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., detail_map: Texture = ..., detail_normal_map: Texture = ..., detail_normal_scale: typing.SupportsFloat | typing.SupportsIndex = ..., detail_repeat: typing.SupportsFloat | typing.SupportsIndex = ..., detail_rough_strength: typing.SupportsFloat | typing.SupportsIndex = ..., detail_strength: typing.SupportsFloat | typing.SupportsIndex = ..., displacement_bias: typing.SupportsFloat | typing.SupportsIndex = ..., displacement_map: Texture = ..., displacement_scale: typing.SupportsFloat | typing.SupportsIndex = ..., emissive: Color | int | str = ..., emissive_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., emissive_map: Texture = ..., env_map: Texture = ..., env_map_intensity: typing.SupportsFloat | typing.SupportsIndex = ..., flat_shading: bool = ..., flow: typing.SupportsFloat | typing.SupportsIndex = ..., flow_foam: typing.SupportsFloat | typing.SupportsIndex = ..., flow_foam_albedo: typing.SupportsFloat | typing.SupportsIndex = ..., flow_period: typing.SupportsFloat | typing.SupportsIndex = ..., flow_tile: typing.SupportsFloat | typing.SupportsIndex = ..., flow_time: typing.SupportsFloat | typing.SupportsIndex = ..., fog: bool = ..., force_single_pass: bool = ..., hair: typing.SupportsFloat | typing.SupportsIndex = ..., map: Texture = ..., metalness: typing.SupportsFloat | typing.SupportsIndex = ..., metalness_map: Texture = ..., name: str = ..., normal_map: Texture = ..., normal_scale: Vector2 = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., ripples: typing.SupportsFloat | typing.SupportsIndex = ..., roughness: typing.SupportsFloat | typing.SupportsIndex = ..., roughness_map: Texture = ..., side: Side = ..., skin: typing.SupportsFloat | typing.SupportsIndex = ..., skin_scatter: typing.SupportsFloat | typing.SupportsIndex = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., terrain_band_normal_scale: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_band_rough_strength: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_band_strength: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_far_end: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_far_start: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_height_blend: typing.SupportsFloat | typing.SupportsIndex = ..., terrain_normal_map: Texture = ..., terrain_weight_map: Texture = ..., tone_mapped: bool = ..., translucency: typing.SupportsFloat | typing.SupportsIndex = ..., translucency_color: Color | int | str = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ..., wireframe: bool = ..., wireframe_linewidth: typing.SupportsFloat | typing.SupportsIndex = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    def set_terrain_band(self, band: typing.SupportsInt | typing.SupportsIndex, albedo: Texture, normal_rough: Texture = None, repeat: typing.SupportsFloat | typing.SupportsIndex = 0.5, roughness: typing.SupportsFloat | typing.SupportsIndex = 0.8999999761581421) -> None:
        """
        One band's repeating set. albedo: LINEAR RGBA, RGB a 0.5-neutral overlay of the macro colour, A the material's height (0.5 = neutral) for the height blend. normal_rough: LINEAR RGBA, RGB a tangent-space normal (0.5 = flat), A a roughness modulation (0.5 = neutral). repeat: repeats per world metre. roughness: the band's base roughness, which replaces the material's where the band covers.
        """
    def set_terrain_band_far_tint(self, band: typing.SupportsInt | typing.SupportsIndex, r: typing.SupportsFloat | typing.SupportsIndex, g: typing.SupportsFloat | typing.SupportsIndex, b: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The linear rgb multiply band 0..3's share of the ground's albedo takes far from the eye: the colour that band's vegetation gives the ground from a distance, over the ground's own. (1, 1, 1) leaves the band as it is. Read with terrain_far_start and terrain_far_end.
        """
    def terrain_band_far_tint(self, band: typing.SupportsInt | typing.SupportsIndex) -> tuple[float, float, float]:
        """
        Band 0..3's far tint as (r, g, b).
        """
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ao_map_intensity(self) -> float:
        ...
    @ao_map_intensity.setter
    def ao_map_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def detail_map(self) -> Texture:
        """
        LINEAR albedo modulation texture, 0.5 = neutral.
        """
    @detail_map.setter
    def detail_map(self, arg0: Texture) -> None:
        ...
    @property
    def detail_normal_map(self) -> Texture:
        """
        LINEAR RGBA: RGB tangent-space normal (0.5 = flat), A = roughness modulation (0.5 = neutral). Inert when None.
        """
    @detail_normal_map.setter
    def detail_normal_map(self, arg0: Texture) -> None:
        ...
    @property
    def detail_normal_scale(self) -> float:
        """
        Tangent-space xy perturbation scale of the detail normal.
        """
    @detail_normal_scale.setter
    def detail_normal_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def detail_repeat(self) -> float:
        """
        Detail repeats per world metre (albedo AND normal layers).
        """
    @detail_repeat.setter
    def detail_repeat(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def detail_rough_strength(self) -> float:
        """
        0..1 strength of the detail roughness modulation.
        """
    @detail_rough_strength.setter
    def detail_rough_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def detail_strength(self) -> float:
        """
        0..1 strength of the detail albedo modulation.
        """
    @detail_strength.setter
    def detail_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def displacement_bias(self) -> float:
        """
        Offset added to the displacement, in scene units (default 0).
        """
    @displacement_bias.setter
    def displacement_bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def displacement_map(self) -> Texture:
        """
        Moves the mesh's vertices along their normals (three.js displacementMap): a vertex moves by map.r * displacement_scale + displacement_bias, in scene units. The mesh needs normals and uv; a 8-bit map steps in 1/255 of the scale, so give a float texture (float_texture) for fine relief. The Vulkan renderer displaces the real geometry (rays, shadows and the path tracer see it) and shades it with normals recomputed from the displaced triangles; see VulkanRenderer.set_displacement_detail for a coarse mesh.
        """
    @displacement_map.setter
    def displacement_map(self, arg0: Texture) -> None:
        ...
    @property
    def displacement_scale(self) -> float:
        """
        Scale of displacement_map, in scene units per unit of the map's red channel (default 1).
        """
    @displacement_scale.setter
    def displacement_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def emissive_intensity(self) -> float:
        ...
    @emissive_intensity.setter
    def emissive_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def env_map_intensity(self) -> float:
        ...
    @env_map_intensity.setter
    def env_map_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flow(self) -> float:
        """
        Running water whose mesh carries its own flow (Vulkan deferred G-buffer only): > 0 turns the flow mode on. The geometry's 'uv2' holds the water's velocity (m/s along world x, z), its 'uv' x the foam (0..1). The normal map, laid over world XZ at flow_tile metres a tile, is carried along the velocity in two crossfaded phases of flow_period s; flow scales its tilt (which grows with the speed too). Foam, broken up by the normal map's alpha, whitens the surface toward flow_foam_albedo and takes flow_foam of a transmissive material's transmission. Set flow_time (s) every frame with needs_update(). 0 (default) = off.
        """
    @flow.setter
    def flow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flow_foam(self) -> float:
        """
        Share of a transmissive material's transmission the flow mode's foam takes (default 1: full foam is opaque).
        """
    @flow_foam.setter
    def flow_foam(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flow_foam_albedo(self) -> float:
        """
        The flow mode's foam albedo (linear grey, default 0.8).
        """
    @flow_foam_albedo.setter
    def flow_foam_albedo(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flow_period(self) -> float:
        """
        Seconds of each of the flow mode's two crossfaded phases (default 1).
        """
    @flow_period.setter
    def flow_period(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flow_tile(self) -> float:
        """
        Metres of water surface per tile of the normal map in flow mode (default 0.5).
        """
    @flow_tile.setter
    def flow_tile(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flow_time(self) -> float:
        """
        The flow mode's clock in seconds: set it every frame (with needs_update()).
        """
    @flow_time.setter
    def flow_time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def hair(self) -> float:
        """
        0..1: shade the mesh as hair cards (Vulkan deferred): a sheen along the strand (the card's v), light through the hair, softer self-shadow. 0 = off.
        """
    @hair.setter
    def hair(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def metalness(self) -> float:
        ...
    @metalness.setter
    def metalness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ripples(self) -> float:
        """
        Flat water under a rotor downwash (renderer.downwash): > 0 gives the G-buffer normal the downwash's concentric rings and its struck disc's roughness, scaled by this value (1 = as tuned). 0 (default) = off. Vulkan deferred G-buffer only. Changed on a material already rendered, call needs_update() as for any material value.
        """
    @ripples.setter
    def ripples(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def roughness(self) -> float:
        ...
    @roughness.setter
    def roughness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def skin(self) -> float:
        """
        0..1: shade the surface as skin (Vulkan deferred): light spreads a few mm under it, red furthest (a softer, red edge between light and shadow, pores fade from the diffuse light), and thin parts glow when lit from behind. 0 = off.
        """
    @skin.setter
    def skin(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def skin_scatter(self) -> float:
        """
        How far light spreads under a skin surface, as a multiple of human skin's (scene units in metres). 1 = human skin.
        """
    @skin_scatter.setter
    def skin_scatter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_band_normal_scale(self) -> float:
        """
        Tangent-space xy perturbation scale of the bands' normals.
        """
    @terrain_band_normal_scale.setter
    def terrain_band_normal_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_band_rough_strength(self) -> float:
        """
        0..1 strength of the bands' roughness modulation.
        """
    @terrain_band_rough_strength.setter
    def terrain_band_rough_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_band_strength(self) -> float:
        """
        0..1 strength of the bands' albedo overlay.
        """
    @terrain_band_strength.setter
    def terrain_band_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_far_end(self) -> float:
        """
        Metres from the camera where the far tints are in full. At or under terrain_far_start (the default, 0 and 0) there is no far tint.
        """
    @terrain_far_end.setter
    def terrain_far_end(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_far_start(self) -> float:
        """
        Metres from the camera where the bands' far tints begin.
        """
    @terrain_far_start.setter
    def terrain_far_start(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_height_blend(self) -> float:
        """
        How sharply coverage turns to the band standing tallest (0 = a plain cross-fade).
        """
    @terrain_height_blend.setter
    def terrain_height_blend(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terrain_normal_map(self) -> Texture:
        """
        LINEAR RGB in the mesh's UVs: the world-space surface normal (n * 0.5 + 0.5), in place of the interpolated vertex normal. Optional.
        """
    @terrain_normal_map.setter
    def terrain_normal_map(self, arg0: Texture) -> None:
        ...
    @property
    def terrain_weight_map(self) -> Texture:
        """
        LINEAR RGBA in the mesh's UVs: the coverage of bands 0..3. A sum under 1 leaves the rest to the macro `map` (roads: all zero). None switches the bands off.
        """
    @terrain_weight_map.setter
    def terrain_weight_map(self, arg0: Texture) -> None:
        ...
    @property
    def translucency(self) -> float:
        ...
    @translucency.setter
    def translucency(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wireframe_linewidth(self) -> float:
        ...
    @wireframe_linewidth.setter
    def wireframe_linewidth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ModelLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes) -> Group:
        """
        Load a model (.obj/.gltf/.glb/.stl/.dae/.json) as a Group. .json is a three.js scene document - what the threepp editor saves - with the document root adopted as the group's child, so a Scene root keeps its environment and userData and is reachable with group.children[0].
        """
    def set_ignore_up_direction(self, ignore: bool) -> None:
        ...
class MountainBackdrop(Group):
    """
    Distant mountain ranges round a play area: one ring of terrain from a kilometre or two out to the horizon (derivative-damped, warped fBm with sharp crests, smooth flanks and gullies; massifs where a shot needs them). Add it to a scene; on VulkanRenderer use Shading.Textured.
    """
    def __init__(self, options: MountainBackdropOptions = ...) -> None:
        ...
    def height_at(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        Height of the ranges at world (x, z); the mesh samples exactly this.
        """
    def set_haze(self, color: Color, sun_color: Color, sun_direction: Vector3, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        PerPixel only: retune the haze (no-op for Textured, which takes scene fog).
        """
    @property
    def mesh(self) -> Mesh:
        """
        The ring itself (share its geometry and material to put the ranges in a second scene).
        """
    @property
    def options(self) -> MountainBackdropOptions:
        """
        A copy of the options it was built with.
        """
class MountainBackdropOptions:
    """
    Options for MountainBackdrop. Radii are metres from the world origin.
    """
    class Shading:
        """
        Members:
        
          PerPixel
        
          Textured
        """
        PerPixel: typing.ClassVar[MountainBackdropOptions.Shading]  # value = <Shading.PerPixel: 0>
        Textured: typing.ClassVar[MountainBackdropOptions.Shading]  # value = <Shading.Textured: 1>
        __members__: typing.ClassVar[dict[str, MountainBackdropOptions.Shading]]  # value = {'PerPixel': <Shading.PerPixel: 0>, 'Textured': <Shading.Textured: 1>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    snow_color: Color
    def __init__(self) -> None:
        ...
    def clear_ground(self) -> None:
        """
        Back to flat ground at 0.
        """
    def set_ground_grid(self, heights: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], x0: typing.SupportsFloat | typing.SupportsIndex, z0: typing.SupportsFloat | typing.SupportsIndex, cell: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The surface the ranges stand on, as a height grid: heights[j, i] is the ground at world (x0 + i * cell, z0 + j * cell), bilinear between, the edge's value beyond. Without one the ground is flat at 0. Copied, so the array can be dropped.
        """
    @property
    def crest_height(self) -> float:
        """
        The thin ridged layer along the crests (m).
        """
    @crest_height.setter
    def crest_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def feature_scale(self) -> float:
        """
        Metres per base-noise period.
        """
    @feature_scale.setter
    def feature_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def full_radius(self) -> float:
        """
        Full height from here outward (m).
        """
    @full_radius.setter
    def full_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def has_ground(self) -> bool:
        ...
    @property
    def haze_color(self) -> Color:
        """
        PerPixel: the sky's colour at the horizon.
        """
    @haze_color.setter
    def haze_color(self, arg0: Color) -> None:
        ...
    @property
    def haze_distance(self) -> float:
        """
        PerPixel: e-folding distance of the haze (m).
        """
    @haze_distance.setter
    def haze_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def haze_sun_color(self) -> Color:
        """
        PerPixel: the haze's tint toward the sun.
        """
    @haze_sun_color.setter
    def haze_sun_color(self, arg0: Color) -> None:
        ...
    @property
    def height(self) -> float:
        """
        Typical height of a range (m).
        """
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def inner_radius(self) -> float:
        """
        The ranges begin to rise here (m).
        """
    @inner_radius.setter
    def inner_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def massifs(self) -> list[Massif]:
        """
        List of Massif (a copy: assign a new list to change it).
        """
    @massifs.setter
    def massifs(self, arg1: collections.abc.Sequence[Massif]) -> None:
        ...
    @property
    def outer_radius(self) -> float:
        """
        Edge of the mesh (m).
        """
    @outer_radius.setter
    def outer_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rock_band_color(self) -> Color:
        """
        The lighter strata.
        """
    @rock_band_color.setter
    def rock_band_color(self, arg0: Color) -> None:
        ...
    @property
    def rock_color(self) -> Color:
        """
        The darker strata.
        """
    @rock_color.setter
    def rock_color(self, arg0: Color) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def segments(self) -> int:
        """
        Around the ring; the ring spacing follows.
        """
    @segments.setter
    def segments(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def shading(self) -> MountainBackdropOptions.Shading:
        """
        PerPixel (GLRenderer only: a ShaderMaterial with its own aerial haze) or Textured (the same rule baked into a colour and a normal map on a MeshStandardMaterial, scene fog for the haze; every renderer, and the one to use on VulkanRenderer).
        """
    @shading.setter
    def shading(self, arg0: MountainBackdropOptions.Shading) -> None:
        ...
    @property
    def sink(self) -> float:
        """
        Inside inner_radius the ranges sit this far (m) under the ground, out of sight.
        """
    @sink.setter
    def sink(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def snow_slope(self) -> float:
        """
        Slope (1 - normal.y) up to which 'snow' lies on open ground. Give snow_color a forest's colour and the rule reads as wooded ridges with bare crags.
        """
    @snow_slope.setter
    def snow_slope(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sun_direction(self) -> Vector3:
        """
        PerPixel: toward the sun.
        """
    @sun_direction.setter
    def sun_direction(self, arg0: Vector3) -> None:
        ...
    @property
    def texels_per_segment(self) -> int:
        """
        Textured: the maps' resolution.
        """
    @texels_per_segment.setter
    def texels_per_segment(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class NoiseModel:
    """
    Per-axis Gaussian noise config shared by every sensor. Densities are continuous-time so the noise is invariant to sample rate: white_noise_density [X/sqrt(Hz)] -> per-sample stddev density/sqrt(dt); random_walk [X/(s*sqrt(Hz))] -> bias increment stddev random_walk*sqrt(dt); constant_bias [X] is a fixed turn-on offset. Same seed + call sequence is deterministic. All-zero = a perfect sensor.
    """
    constant_bias: Vector3
    random_walk: Vector3
    white_noise_density: Vector3
    def __init__(self, white_noise_density: Vector3 = ..., random_walk: Vector3 = ..., constant_bias: Vector3 = ..., seed: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class NoiseType:
    """
    Members:
    
      fBm
    
      Ridged
    
      Hybrid
    
      Ranges
    
      Mesas
    """
    Hybrid: typing.ClassVar[NoiseType]  # value = <NoiseType.Hybrid: 2>
    Mesas: typing.ClassVar[NoiseType]  # value = <NoiseType.Mesas: 4>
    Ranges: typing.ClassVar[NoiseType]  # value = <NoiseType.Ranges: 3>
    Ridged: typing.ClassVar[NoiseType]  # value = <NoiseType.Ridged: 1>
    __members__: typing.ClassVar[dict[str, NoiseType]]  # value = {'fBm': <NoiseType.fBm: 0>, 'Ridged': <NoiseType.Ridged: 1>, 'Hybrid': <NoiseType.Hybrid: 2>, 'Ranges': <NoiseType.Ranges: 3>, 'Mesas': <NoiseType.Mesas: 4>}
    fBm: typing.ClassVar[NoiseType]  # value = <NoiseType.fBm: 0>
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class NumberKeyframeTrack(KeyframeTrack):
    def __init__(self, name: str, times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], interpolation: Interpolation | None = None) -> None:
        ...
class OBJLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes, try_load_mtl: bool = True) -> Group:
        ...
class Object3D:
    cast_shadow: bool
    frustum_culled: bool
    layers: Layers
    matrix_auto_update: bool
    name: str
    position: Vector3
    quaternion: Quaternion
    receive_shadow: bool
    rotation: Euler
    scale: Vector3
    up: Vector3
    visible: bool
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def add(self, *args) -> None:
        """
        Add each object as a child. The scene keeps the C++ object, not the Python one: keep a reference of your own to an instance of a class you derived, or children, parent and a raycast give it back as the threepp class, without your attributes and methods.
        """
    def clear(self) -> None:
        ...
    def clone(self, recursive: bool = True) -> Object3D:
        ...
    def copy(self, source: typing.Any, recursive: bool = True) -> None:
        ...
    def get_object_by_name(self, name: str) -> Object3D:
        ...
    def get_user_data(self, key: str) -> typing.Any:
        """
        String userData entry for `key`, or None when absent or not a string. The editor's spline/physics/script configs live here as flat 'key=value;...' strings.
        """
    def get_world_direction(self) -> Vector3:
        ...
    def get_world_position(self) -> Vector3:
        ...
    def get_world_quaternion(self) -> Quaternion:
        ...
    def get_world_scale(self) -> Vector3:
        ...
    def local_to_world(self, vector: Vector3) -> Vector3:
        ...
    @typing.overload
    def look_at(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def look_at(self, vector: Vector3) -> None:
        ...
    def remove(self, object: typing.Any) -> None:
        ...
    def remove_from_parent(self) -> None:
        ...
    def rotate_on_axis(self, axis: Vector3, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_x(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_y(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_z(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_user_data(self, key: str, value: str) -> None:
        """
        Set the string userData entry for `key`; an empty value removes it. This is how a GENERATOR script authors physics, a sensor or a script onto the content it builds - the same flat 'key=value;...' strings the inspector writes.
        """
    def translate_x(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_y(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_z(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def traverse(self, callback: collections.abc.Callable[[typing.Any], None]) -> None:
        ...
    def update_matrix(self) -> None:
        ...
    def update_matrix_world(self, force: bool = False) -> None:
        ...
    def world_to_local(self, vector: Vector3) -> Vector3:
        ...
    @property
    def children(self) -> list[Object3D]:
        ...
    @property
    def id(self) -> int:
        ...
    @property
    def matrix_world(self) -> Matrix4:
        ...
    @property
    def parent(self) -> Object3D:
        ...
    @property
    def ray_cast_shadow(self) -> bool | None:
        """
        Vulkan ray-traced shadow override: True casts (also for geometry under a Camera, which casts no ray shadow by default), False never casts (still seen by reflections), None keeps the default. Read off the mesh, else its nearest ancestor that sets one. None by default.
        """
    @ray_cast_shadow.setter
    def ray_cast_shadow(self, arg1: bool | None) -> None:
        ...
    @property
    def ray_shadow_distance(self) -> float:
        """
        Vulkan ray-traced shadow level of detail: each instance whose bounds lie wholly farther than this many metres from the eye is left out of the shadow and GI rays (sun, soft sun, translucency, fog shafts, GI and probe rays; reflections still see it), so a dense far forest stops costing every shadow ray its triangles. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_distance.setter
    def ray_shadow_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_from(self) -> float:
        """
        The reverse of ray_shadow_distance, for a far shadow proxy such as impostor cards: an instance whose bounds reach nearer than this many metres casts no ray-traced shadow, and one wholly beyond it casts even while its LOD fade (InstancedMesh.set_fades) hides it from the raster. Set it to the detailed mesh's ray_shadow_distance so each tree casts from exactly one of the two. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_from.setter
    def ray_shadow_from(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_stand_in(self) -> bool:
        """
        For the last level of detail that is a model, where a flat picture (a transparent material, which casts no shadow) is drawn in its place farther off. True: an instance that its LOD fade (Mesh.set_fade, InstancedMesh.set_fades) takes out goes on casting its Vulkan ray-traced shadow, so the light on the ground stays as it was where the levels change hands. The picture is not darkened by the model it stands for, and no reflection shows the model. Fade 0 is out; fade 0 with the complement set has yet to come in and casts nothing. Read off the mesh, else its nearest ancestor that sets one. False by default.
        """
    @ray_shadow_stand_in.setter
    def ray_shadow_stand_in(self, arg1: bool) -> None:
        ...
    @property
    def render_order(self) -> int:
        ...
    @render_order.setter
    def render_order(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def resident(self) -> bool:
        """
        Vulkan renderer hint for a mesh that waits hidden to be shown (a brake light, a muzzle flash): it gets its renderer entries (geometry upload, BLAS, TLAS instance), hidden, from the first render that sees it, so its first show (visible or material.visible True) costs what any later toggle costs instead of a structural scene rebuild. A mesh that has been drawn keeps its entries while hidden anyway; this is for one hidden before it was ever drawn. The price is paid up front, so set it only on meshes that will be shown. Set on a hidden mesh after it was rendered, the next render builds its entries; clearing it keeps the entries a mesh has. False by default; checked on the mesh itself, not inherited; no effect on overlays, particle billboards, ParticleFields or LOD levels.
        """
    @resident.setter
    def resident(self, arg0: bool) -> None:
        ...
    @property
    def uuid(self) -> str:
        ...
class Ocean(DisplacedMesh):
    def __init__(self, size: typing.SupportsFloat | typing.SupportsIndex = 1000.0, resolution: typing.SupportsInt | typing.SupportsIndex = 512, wind_speed: typing.SupportsFloat | typing.SupportsIndex = 10.0, wind_theta: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579, choppiness: typing.SupportsFloat | typing.SupportsIndex = 0.550000011920929, wave_scale: typing.SupportsFloat | typing.SupportsIndex = 1.0, tile_size_1: typing.SupportsFloat | typing.SupportsIndex = -1.0, tile_size_2: typing.SupportsFloat | typing.SupportsIndex = -1.0, fft_size: typing.SupportsInt | typing.SupportsIndex = 1024, size_z: typing.SupportsFloat | typing.SupportsIndex = 0.0, resolution_z: typing.SupportsInt | typing.SupportsIndex = 0, look: str = 'auto', fetch: typing.SupportsFloat | typing.SupportsIndex = 0.0, horizon: bool = False) -> None:
        """
        A ready-to-use FFT ocean. Add it to a Scene and render with either renderer. size is the local-X extent (m); size_z=0 makes a square, >0 a rectangle (the wave field is unaffected). horizon=True is the open sea: no edge, the water reaches the horizon (size then sets only the wave scale). The mesh is a quadtree of patches round the camera, fine near it and coarser with distance; resolution and resolution_z are not read. fft_size caps the per-cascade FFT resolutions (band-passed cascades auto-size below it). tile_size_1/2 default to -1 = auto: scaled from the larger extent (a 1000 m ocean gets the classic 127/9.3 bands, a 16 m pond gets dm-scale ripples); 0 disables a cascade, >0 pins it. Ponds also want wind_speed 2-5. look picks the water material: 'auto' = pond recipe under 100 m, ocean above; 'ocean'/'pond' pin it regardless of scale; 'fjord' is the glacial recipe whose turquoise comes from volume SCATTERING (Vulkan deferred only). fetch (m) = 0 is a fully developed sea (long swell); 20e3-40e3 gives the shorter, steeper JONSWAP chop of a coastal sea (see Params.fetch). wind_theta is the direction the wind blows TOWARD (radians, (cos, sin) in world XZ, 0 = toward +X).
        """
    def set_weather(self, weather: Weather) -> None:
        """
        Take the wind speed and direction, fetch and swell of a Weather. Live like set_wind; call it again after changing the weather (the ocean keeps no reference to it).
        """
    def set_wind(self, speed: typing.SupportsFloat | typing.SupportsIndex, theta: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set wind speed (m/s) and direction (radians). Live: the renderer regenerates the spectra next frame and the sea morphs smoothly into the new state.
        """
    def warp_toward(self, world_x: typing.SupportsFloat | typing.SupportsIndex, world_z: typing.SupportsFloat | typing.SupportsIndex, coef_a: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612) -> None:
        """
        Pack vertex density toward a world-space focus point (e.g. the camera). Call each frame before render().
        """
class OctahedronGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, detail: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
class OrbitControls:
    auto_rotate: bool
    enable_damping: bool
    enable_pan: bool
    enable_rotate: bool
    enable_zoom: bool
    enabled: bool
    target: Vector3
    def __init__(self, camera: Camera, canvas: Canvas) -> None:
        ...
    def update(self) -> bool:
        ...
    @property
    def auto_rotate_speed(self) -> float:
        ...
    @auto_rotate_speed.setter
    def auto_rotate_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def damping_factor(self) -> float:
        ...
    @damping_factor.setter
    def damping_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_distance(self) -> float:
        ...
    @max_distance.setter
    def max_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_distance(self) -> float:
        ...
    @min_distance.setter
    def min_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rotate_speed(self) -> float:
        ...
    @rotate_speed.setter
    def rotate_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def zoom_speed(self) -> float:
        ...
    @zoom_speed.setter
    def zoom_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class OrthographicCamera(Camera):
    def __init__(self, left: typing.SupportsFloat | typing.SupportsIndex = -1.0, right: typing.SupportsFloat | typing.SupportsIndex = 1.0, top: typing.SupportsFloat | typing.SupportsIndex = 1.0, bottom: typing.SupportsFloat | typing.SupportsIndex = -1.0, near: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612, far: typing.SupportsFloat | typing.SupportsIndex = 2000.0) -> None:
        ...
    def update_projection_matrix(self) -> None:
        ...
    @property
    def bottom(self) -> float:
        ...
    @bottom.setter
    def bottom(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def left(self) -> float:
        ...
    @left.setter
    def left(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def right(self) -> float:
        ...
    @right.setter
    def right(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def top(self) -> float:
        ...
    @top.setter
    def top(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class OutlinePass(Pass):
    """
    A glowing outline around the selected objects (visible_edge_color where in view, hidden_edge_color where something hides them). Only meshes and sprites take part.
    """
    hidden_edge_color: Color
    pattern_texture: Texture
    resolution: Vector2
    use_pattern_texture: bool
    visible_edge_color: Color
    def __init__(self, resolution: Vector2, scene: Scene, camera: Camera, selected_objects: typing.Any = None) -> None:
        ...
    @property
    def down_sample_ratio(self) -> float:
        """
        Takes effect on the next set_size.
        """
    @down_sample_ratio.setter
    def down_sample_ratio(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def edge_glow(self) -> float:
        """
        A wider, softer copy of the edge; 0 is a crisp line.
        """
    @edge_glow.setter
    def edge_glow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def edge_strength(self) -> float:
        """
        Multiplies the edge (linear light) before it is added.
        """
    @edge_strength.setter
    def edge_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def edge_thickness(self) -> float:
        """
        Edge blur width in downsampled pixels, up to 4.
        """
    @edge_thickness.setter
    def edge_thickness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pulse_period(self) -> float:
        """
        Seconds-ish period of a brightness pulse; 0 = off.
        """
    @pulse_period.setter
    def pulse_period(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def selected_objects(self) -> list:
        """
        The objects to outline (a Group outlines every mesh under it). The getter returns a FRESH list: `p.selected_objects.append(m)` changes nothing. Assign a whole list instead: `p.selected_objects = [m]`. The pass keeps the objects alive.
        """
    @selected_objects.setter
    def selected_objects(self, arg1: collections.abc.Iterable) -> None:
        ...
class OutputPass(Pass):
    """
    Tone mapping + output colour space. The composer appends one implicitly; add it explicitly only when a later pass needs display-ready input, or to set a white balance or a colour grade: the same two stages, in the same order and with the same math, as VulkanRenderer.set_white_balance / set_color_grade, so one look reads the same on both renderers. Both default to off and then cost nothing.
    """
    def __init__(self) -> None:
        ...
    def set_color_grade(self, lift: Vector3 = ..., gamma: Vector3 = ..., gain: Vector3 = ..., saturation: typing.SupportsFloat | typing.SupportsIndex = 1.0, contrast: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Lift/gamma/gain wheels + saturation + contrast on the display-referred (sRGB-encoded) result, after the tone map. Defaults = identity = off.
        """
    def set_white_balance(self, temperature: typing.SupportsFloat | typing.SupportsIndex = 6500.0, tint: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Scene-illuminant white balance, applied in linear before the tone curve: Kelvin on the Planckian locus (6500 = neutral = off), tint green(-)/magenta(+).
        """
class PMREMGenerator:
    """
    Turns a Scene into an environment map (GLRenderer only). Keeps the renderer alive.
    """
    def __init__(self, renderer: GLRenderer) -> None:
        ...
    def from_scene(self, scene: Scene, sigma: typing.SupportsFloat | typing.SupportsIndex = 0.0, near: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612, far: typing.SupportsFloat | typing.SupportsIndex = 100.0, size: typing.SupportsInt | typing.SupportsIndex = 256, position: Vector3 | None = None) -> Texture:
        """
        Render `scene` into a cube from `position` and return it as an equirectangular HalfFloat environment Texture, for scene.environment (or scene.background). `sigma` is a Gaussian blur in radians (0.04 suits RoomEnvironment); `size` is the cube face edge. The texture lives on the GPU of the renderer that made it and stays valid while referenced, independent of this generator.
        """
class PalletRack(Group):
    """
    A run of selective pallet racking with loaded EUR pallets, along x with its aisle side towards +z. Its origin is on the floor, in the middle. Drawn instanced; the same params give the same rack. Each child but the feet is an LOD of two instanced meshes, the second with what is smaller than a pixel from 12 m on left out. A view added with VulkanRenderer.add_view shows what the main camera chose: for a robot's camera, set auto_update of the LODs to False before the first frame, and all stay detailed.
    """
    @staticmethod
    def pallets_per_bay(bay_width: typing.SupportsFloat | typing.SupportsIndex) -> int:
        ...
    def __init__(self, params: PalletRackParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for the steel: uprights, bracing, beams and guards.
        """
    @property
    def height(self) -> float:
        ...
    @property
    def length(self) -> float:
        """
        Over the uprights, of the first run.
        """
    @property
    def params(self) -> PalletRackParams:
        """
        A copy: a rack does not change.
        """
    @property
    def places(self) -> list[PalletRackPlace]:
        ...
class PalletRackParams:
    """
    Lengths in metres.
    """
    beam_color: Color
    guard_color: Color
    upright_color: Color
    def __init__(self) -> None:
        ...
    @property
    def bay_width(self) -> float:
        """
        Clear width between uprights: 2.7 holds three pallets, 1.8 two.
        """
    @bay_width.setter
    def bay_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bays(self) -> int:
        ...
    @bays.setter
    def bays(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def clearance(self) -> float:
        """
        Free height over the goods, up to the next beam.
        """
    @clearance.setter
    def clearance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def depth(self) -> float:
        """
        Over the uprights. The pallets reach 50 mm out on both sides of 1.1.
        """
    @depth.setter
    def depth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def fill(self) -> float:
        """
        Share of the places that hold a pallet.
        """
    @fill.setter
    def fill(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def floor_pallets(self) -> bool:
        """
        Pallets under the first beam too.
        """
    @floor_pallets.setter
    def floor_pallets(self, arg0: bool) -> None:
        ...
    @property
    def guards(self) -> bool:
        """
        Column guards on the aisle side.
        """
    @guards.setter
    def guards(self, arg0: bool) -> None:
        ...
    @property
    def headroom(self) -> float:
        """
        Uprights above the last beam.
        """
    @headroom.setter
    def headroom(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def labels(self) -> bool:
        """
        With bars, on the beams under the pallets.
        """
    @labels.setter
    def labels(self, arg0: bool) -> None:
        ...
    @property
    def level_height(self) -> float:
        """
        Floor to the top of the first beam, and from beam to beam.
        """
    @level_height.setter
    def level_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def levels(self) -> int:
        """
        Pairs of beams above each other.
        """
    @levels.setter
    def levels(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def runs(self) -> list[PalletRackRun]:
        """
        Several runs, instead of one of `bays` at the origin. A copy: assign a list to change it.
        """
    @runs.setter
    def runs(self, arg1: collections.abc.Sequence[PalletRackRun]) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class PalletRackPlace:
    """
    A place for a pallet, in the rack's frame.
    """
    @property
    def bay(self) -> int:
        ...
    @property
    def colliders(self) -> list[ColliderBox]:
        """
        The pallet and its goods, in the frame of position and yaw.
        """
    @property
    def column(self) -> int:
        """
        Along the bay, from -x.
        """
    @property
    def level(self) -> int:
        """
        0 is the floor.
        """
    @property
    def load(self) -> LoadKind:
        ...
    @property
    def load_height(self) -> float:
        """
        Of the goods, without the pallet.
        """
    @property
    def occupied(self) -> bool:
        ...
    @property
    def position(self) -> Vector3:
        """
        Under the middle of the pallet.
        """
    @property
    def run(self) -> int:
        """
        Of PalletRackParams.runs.
        """
    @property
    def yaw(self) -> float:
        """
        About y, of a pallet with its length along x.
        """
class PalletRackRun:
    """
    Where a run of racking stands: its origin on the floor, its turn about y, and its bays.
    """
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: PalletRackRun) -> bool:
        ...
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, z: typing.SupportsFloat | typing.SupportsIndex = 0.0, yaw: typing.SupportsFloat | typing.SupportsIndex = 0.0, bays: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def bays(self) -> int:
        ...
    @bays.setter
    def bays(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def x(self) -> float:
        ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def yaw(self) -> float:
        ...
    @yaw.setter
    def yaw(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z(self) -> float:
        ...
    @z.setter
    def z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ParticleField(Mesh):
    class BillboardRepr:
        enabled: bool
        @property
        def alpha_over(self) -> bool:
            """
            Composite premultiplied SRC_ALPHA-over instead of additive, so a sprite OCCLUDES what is behind it. Nothing is sorted: draws go in field order and, within a field, in SLOT order, so submit back-to-front for correct blending.
            """
        @alpha_over.setter
        def alpha_over(self, arg0: bool) -> None:
            ...
        @property
        def attribute_coverage(self) -> bool:
            """
            In alpha_over mode, multiply each sprite's coverage by its own attribute alpha (clamped to 0..1), so a simulation can thin a parcel out as it ages. Off by default. Needs Config.attributes.
            """
        @attribute_coverage.setter
        def attribute_coverage(self, arg0: bool) -> None:
            ...
        @property
        def bright_jitter(self) -> float:
            """
            Per-particle brightness spread, hashed.
            """
        @bright_jitter.setter
        def bright_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def color_cool(self) -> Color:
            """
            Linear HDR radiance at end of life.
            """
        @color_cool.setter
        def color_cool(self, arg0: Color) -> None:
            ...
        @property
        def color_hot(self) -> Color:
            """
            Linear HDR radiance at age 0.
            """
        @color_hot.setter
        def color_hot(self, arg0: Color) -> None:
            ...
        @property
        def core_weight(self) -> float:
            """
            Weight of the fixed 1-2 px core dot under the softness-shaped skirt. 0.85 (the default) is the pre-knob look; big soft smoke parcels set ~0 so a dense field stops speckling.
            """
        @core_weight.setter
        def core_weight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def fade_power(self) -> float:
            """
            Brightness over life: (1 - age_frac)^fade_power. 0 = no fade (rain).
            """
        @fade_power.setter
        def fade_power(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def fog(self) -> float:
            """
            Share of the camera leg's fog (scene.fog, set_height_fog, the underwater murk) that dims the sprites: exp(-fog x optical depth). 1 (default) = physical; 0 = unfogged, as material.fog = False; in between for sky-scale sprites km away, whose sky is fogged by a horizon band, not by its distance.
            """
        @fog.setter
        def fog(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def glow(self) -> float:
            """
            > 0 gives this field its own bloom pyramid. 0 skips the whole chain (what weather wants — 300k rain streaks have nothing to bloom).
            """
        @glow.setter
        def glow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def glow_threshold(self) -> float:
            """
            Bright-pass knee for this field's own pyramid. 0 = no bright pass.
            """
        @glow_threshold.setter
        def glow_threshold(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def intensity(self) -> float:
            """
            HDR scale on both colours. Additive over a field the camera stands INSIDE — rain wants ~0.07, not ~0.5.
            """
        @intensity.setter
        def intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lit(self) -> bool:
            """
            Per-particle radiance = colour x (ambient + sun x HG phase), from the scene's own sun. One lobe per particle — no shadow ray, no cluster walk.
            """
        @lit.setter
        def lit(self, arg0: bool) -> None:
            ...
        @property
        def lit_ambient(self) -> float:
            """
            Ambient radiance FLOOR added to the scene's summed AmbientLights, in the same linear units — how dark the shaded side of a sprite is allowed to get. An IBL-lit scene carries no AmbientLight, so a scale on it would be a scale on zero.
            """
        @lit_ambient.setter
        def lit_ambient(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lit_phase_g(self) -> float:
            """
            Henyey-Greenstein asymmetry for that lobe. ~0.35 = the forward-ish scattering of a water parcel; 0 = isotropic.
            """
        @lit_phase_g.setter
        def lit_phase_g(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lod_fade(self) -> float:
            """
            Metres of ramp above lod_near over which the quad fades IN.
            """
        @lod_fade.setter
        def lod_fade(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lod_near(self) -> float:
            """
            Quads CLOSER than this collapse — MeshRepr.lod_far is the complementary gate on the same field. 0 = off.
            """
        @lod_near.setter
        def lod_near(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def near_fade(self) -> float:
            """
            Fade the sprite out below this camera distance (m). 0 = off.
            """
        @near_fade.setter
        def near_fade(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def opacity(self) -> float:
            """
            Coverage scale in alpha_over mode, before the texture/procedural falloff. Ignored when additive.
            """
        @opacity.setter
        def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def size_scale(self) -> float:
            """
            Multiplies the particle radius.
            """
        @size_scale.setter
        def size_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def size_taper(self) -> float:
            """
            Radius over life: r *= (1 - size_taper * age_frac). Default 0.55. The Vulkan renderer clamps it to [0, 1]: 0 keeps the size, 1 shrinks the sprite to nothing at the end of its life. A negative value acts as 0; it does not make the puff grow.
            """
        @size_taper.setter
        def size_taper(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def soft_distance(self) -> float:
            """
            Soft particles: fade the sprite toward the scene behind it over this many metres of view depth, so a quad through the ground meets it as a gradient instead of a hard line. 0 = off (the default). Vulkan only.
            """
        @soft_distance.setter
        def soft_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def softness(self) -> float:
            """
            0 = a tight spark, 1 = a broad glow.
            """
        @softness.setter
        def softness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def splash_ring_width(self) -> float:
            """
            Annulus width as a fraction of the splash ring's radius (1 = a filled disc). Only means anything with emitter.surface.splash_seconds > 0.
            """
        @splash_ring_width.setter
        def splash_ring_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stretch_max(self) -> float:
            """
            Streak cap in multiples of the radius (WORLD units).
            """
        @stretch_max.setter
        def stretch_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stretch_max_screen(self) -> float:
            """
            Streak cap as a fraction of the frame HEIGHT (NDC). 0 = off; ~0.045 stops the nearest drop painting a bar across the frame.
            """
        @stretch_max_screen.setter
        def stretch_max_screen(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stretch_seconds(self) -> float:
            """
            Seconds of travel to smear the quad over, along the particle's own analytic velocity. 0 = a round sprite; rain without this reads as HAIL.
            """
        @stretch_seconds.setter
        def stretch_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def sun_geometry_shadow(self) -> bool:
            """
            Let the SCENE shadow the sprites, not only the field's own dust: one ray query per particle toward the sun against the scene's acceleration structure, folded into the same T_sun the volume march produces. A wake under a ship's counter goes dark; a wake in open water is unchanged. False by default and read only when volume_shadow > 0, so nothing that predates the flag moves. WATER IS NOT AN OCCLUDER (the ray steps past it) because the renderer carries water on the opaque visibility mask, and glass and blended geometry are culled outright. Needs VK_KHR_ray_query; without it the sun term is silently the volume-only one.
            """
        @sun_geometry_shadow.setter
        def sun_geometry_shadow(self, arg0: bool) -> None:
            ...
        @property
        def texture(self) -> Texture:
            """
            Optional sprite that MODULATES the procedural quad (rgb tint x alpha). None binds a 1x1 white default.
            """
        @texture.setter
        def texture(self, arg0: Texture) -> None:
            ...
        @property
        def volume_ambient(self) -> float:
            """
            Floor under the sun term, so the shadowed side of the volume does not go black. Only read when volume_shadow > 0.
            """
        @volume_ambient.setter
        def volume_ambient(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def volume_extinction(self) -> float:
            """
            Dim each sprite by the transmittance of the field's OWN DensityRepr volume between it and the camera, as pow(T_cam, this). 1 is the physically honest answer; >1 is a 'more dust' grade that does not disturb sigma_per_particle (which the deferred fog march also reads). 0 is an EXACT no-op — the shader takes a uniform branch around the march. This is what puts DUST LANES across a nebula: additive blending is orderless and therefore carries zero occlusion information, and this is the occlusion, from the medium the same particles collectively are. Needs DensityRepr on.
            """
        @volume_extinction.setter
        def volume_extinction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def volume_shadow(self) -> float:
            """
            Mix each sprite toward T_sun * (volume_ambient + volume_sun_gain * HG(V.L)) — the transmittance from the sprite to the sun through the same volume, times one phase lobe. 0 = unshadowed (the pre-change look and an exact no-op), 1 = fully replace. This is the LIT RIM and the self-shadowed interior. Needs DensityRepr on.
            """
        @volume_shadow.setter
        def volume_shadow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def volume_sun_gain(self) -> float:
            """
            Scale on the sun's own contribution through T_sun. Unitless — it multiplies the HG lobe (whose asymmetry is lit_phase_g), not a radiance, because the sprite's colour already IS its radiance.
            """
        @volume_sun_gain.setter
        def volume_sun_gain(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Config:
        def __init__(self) -> None:
            ...
        @property
        def attributes(self) -> bool:
            """
            Allocate the per-particle vec4 appearance buffer (rgb = linear HDR radiance, a reserved). It rides the POSITIONS' path exactly: under Ownership.Interop it is a second exported allocation handed back by the same enable_particle_field_interop call and snapshotted by the same per-frame copy, so positions and colours can never diverge. With it on, BillboardRepr uses attribute.rgb INSTEAD of the color_hot/color_cool ramp — one scheme or the other, never a blend.
            """
        @attributes.setter
        def attributes(self, arg0: bool) -> None:
            ...
        @property
        def capacity(self) -> int:
            """
            Fixed for life — a field is created ONCE at its final capacity and never resized (creating/destroying one is a structural scene change: entry re-expansion, device idle, TAA history clear). Park a field with set_live_count(0) instead.
            """
        @capacity.setter
        def capacity(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def host_stable_slots(self) -> bool:
            """
            HostRing only: the host promises index i is the SAME particle in every submit (fixed pool, dead slots left at w < 0, no compaction). That makes the previous ring slot a real prevPositions buffer, which is what BillboardRepr.stretch_seconds — the velocity streak — needs; without the promise the stretch stays off on a host field. A frame the host skips falls back to round sprites rather than smearing over two steps, and a freshly spawned slot streaks from its predecessor for one frame (bounded by stretch_max; spend it under a fade-in).
            """
        @host_stable_slots.setter
        def host_stable_slots(self, arg0: bool) -> None:
            ...
        @property
        def orientations(self) -> bool:
            """
            Allocate the snorm16x4 per-particle orientation buffer.
            """
        @orientations.setter
        def orientations(self, arg0: bool) -> None:
            ...
        @property
        def ownership(self) -> ParticleField.Ownership:
            """
            Who writes the positions.
            """
        @ownership.setter
        def ownership(self, arg0: ParticleField.Ownership) -> None:
            ...
        @property
        def uniform_radius(self) -> float:
            """
            World radius the MeshRepr proxy geometry is authored at; also the billboard/density size reference.
            """
        @uniform_radius.setter
        def uniform_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def w_semantic(self) -> ParticleField.WSemantic:
            """
            What the w channel means.
            """
        @w_semantic.setter
        def w_semantic(self, arg0: ParticleField.WSemantic) -> None:
            ...
    class DensityRepr:
        enabled: bool
        @property
        def albedo(self) -> Color:
            """
            Scattering albedo of THIS medium. Snow is bright; a rain curtain is dark.
            """
        @albedo.setter
        def albedo(self, arg0: Color) -> None:
            ...
        @property
        def anisotropy(self) -> float:
            """
            HG g for this medium.
            """
        @anisotropy.setter
        def anisotropy(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def center(self) -> Vector3:
            """
            World centre of the volume box.
            """
        @center.setter
        def center(self, arg0: Vector3) -> None:
            ...
        @property
        def emissive_intensity(self) -> float:
            """
            HDR radiance scale of the analytic blackbody flame ramp. 0 = the exact no-op (pure dust).
            """
        @emissive_intensity.setter
        def emissive_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def half_extent(self) -> Vector3:
            """
            World half-size per axis.
            """
        @half_extent.setter
        def half_extent(self, arg0: Vector3) -> None:
            ...
        @property
        def resolution(self) -> int:
            """
            Voxels per axis — LATCHED at the first enable (set it via set_density_repr).
            """
        @property
        def sigma_per_particle(self) -> float:
            """
            Extinction (1/m) one particle contributes. Total optical mass is N * sigma — a 300k weather field wants hundredths, not units.
            """
        @sigma_per_particle.setter
        def sigma_per_particle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def temp_bottom_k(self) -> float:
            ...
        @temp_bottom_k.setter
        def temp_bottom_k(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def temp_falloff(self) -> float:
            ...
        @temp_falloff.setter
        def temp_falloff(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def temp_top_k(self) -> float:
            ...
        @temp_top_k.setter
        def temp_top_k(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class EmitterParams:
        class Surface:
            def __init__(self) -> None:
                ...
            @property
            def bias(self) -> float:
                """
                Metres above the baked surface the particle CENTRE rests; ~its own size.
                """
            @bias.setter
            def bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def enabled(self) -> bool:
                """
                Solve each slot's landing against a top-down height bake of the scene, inside the same closed form. Snow rests; rain splashes.
                """
            @enabled.setter
            def enabled(self, arg0: bool) -> None:
                ...
            @property
            def extent(self) -> float:
                """
                Half-size of the square bake footprint (field-local m). 0 = use spawn_half_extent.xz, which is also the toroidal wrap period.
                """
            @extent.setter
            def extent(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def fade_seconds(self) -> float:
                ...
            @fade_seconds.setter
            def fade_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def resolution(self) -> int:
                """
                Texels per axis, clamped to [16, 1024]. Sampled NEAREST by design.
                """
            @resolution.setter
            def resolution(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
                ...
            @property
            def rest_jitter(self) -> float:
                ...
            @rest_jitter.setter
            def rest_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def rest_seconds(self) -> float:
                ...
            @rest_seconds.setter
            def rest_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def search_bottom(self) -> float:
                """
                Vertical search band, field-local. top == bottom = derive it.
                """
            @search_bottom.setter
            def search_bottom(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def search_top(self) -> float:
                ...
            @search_top.setter
            def search_top(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def splash_grow(self) -> float:
                """
                Ring radius at the end of the splash, in multiples of the drop radius.
                """
            @splash_grow.setter
            def splash_grow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def splash_seconds(self) -> float:
                """
                > 0 makes a landed drop an expanding flat RING for this long instead of resting. Drawn by the billboard representation.
                """
            @splash_seconds.setter
            def splash_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        def __init__(self) -> None:
            ...
        @property
        def accel(self) -> Vector3:
            """
            Constant acceleration (m/s^2). Falling snow and rain use ZERO — they are at terminal velocity.
            """
        @accel.setter
        def accel(self, arg0: Vector3) -> None:
            ...
        @property
        def drift_amplitude(self) -> float:
            """
            metres
            """
        @drift_amplitude.setter
        def drift_amplitude(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drift_frequency(self) -> float:
            """
            Hz of the slowest term.
            """
        @drift_frequency.setter
        def drift_frequency(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drift_growth(self) -> float:
            """
            0 = constant, 1 = ramps in over the life.
            """
        @drift_growth.setter
        def drift_growth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drift_scale(self) -> float:
            """
            Metres of spatial wavelength (turns wobble into travelling gusts); 0 = per-slot phase only.
            """
        @drift_scale.setter
        def drift_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def duty_cycle(self) -> float:
            """
            Alive fraction of the period, (0,1].
            """
        @duty_cycle.setter
        def duty_cycle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def follow(self) -> bool:
            """
            Wrap the field toroidally into a lateral box centred on set_follow_center() — weather instead of a patch. The wrap PERIOD is 2 * spawn_half_extent.xz, so author the slab accordingly. Y is never wrapped.
            """
        @follow.setter
        def follow(self, arg0: bool) -> None:
            ...
        @property
        def follow_snap(self) -> float:
            """
            Lattice (m) the follow centre is snapped to; 0 = no snapping. Choose an integer number of density voxels when the field also carries a DensityRepr, or the haze visibly swims.
            """
        @follow_snap.setter
        def follow_snap(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lifetime(self) -> float:
            """
            Slot repeat period (s). It has to CONTAIN the whole story: fall, land, rest/splash, fade.
            """
        @lifetime.setter
        def lifetime(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lifetime_jitter(self) -> float:
            ...
        @lifetime_jitter.setter
        def lifetime_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def seed(self) -> int:
            ...
        @seed.setter
        def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def size(self) -> float:
            """
            Per-particle radius in METRES, written into w. Sizes here are metres, not pixels — a 2.4 cm proxy centimetres from the lens paints 150 px.
            """
        @size.setter
        def size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def size_jitter(self) -> float:
            ...
        @size_jitter.setter
        def size_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def spawn_center(self) -> Vector3:
            """
            Birth region centre, FIELD-LOCAL.
            """
        @spawn_center.setter
        def spawn_center(self, arg0: Vector3) -> None:
            ...
        @property
        def spawn_half_extent(self) -> Vector3:
            """
            Birth region half-size. A thin slab is an emission plane — author snow/rain as a slab at the TOP with lifetime = height / speed, not as a box the size of the volume.
            """
        @spawn_half_extent.setter
        def spawn_half_extent(self, arg0: Vector3) -> None:
            ...
        @property
        def speed_spread(self) -> float:
            """
            Isotropic per-particle perturbation of the velocity (m/s).
            """
        @speed_spread.setter
        def speed_spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def surface(self) -> ParticleField.EmitterParams.Surface:
            """
            Analytic landing (rest / splash) against a baked height map.
            """
        @surface.setter
        def surface(self, arg0: ParticleField.EmitterParams.Surface) -> None:
            ...
        @property
        def velocity(self) -> Vector3:
            """
            Initial velocity (m/s).
            """
        @velocity.setter
        def velocity(self, arg0: Vector3) -> None:
            ...
        @property
        def wind(self) -> Vector3:
            """
            Uniform horizontal drift (m/s), summed with velocity. Usually animated.
            """
        @wind.setter
        def wind(self, arg0: Vector3) -> None:
            ...
    class GridSmoke:
        """
        An Eulerian smoke solved on the device over the field's DensityRepr box: the velocity on the cells' faces, MacCormack advection, vorticity confinement and a Jacobi pressure projection, the air on half as many cells per axis as the smoke. Make one with ParticleField.create_grid_smoke and set `time` (the application's clock, seconds) every frame; the renderer runs the whole steps owed since the last frame. Sources, colliders and boxes are in WORLD space. FIRE: a source's `fuel` burns where the air is hot enough and has oxygen left, turning into heat, soot and gas (the burn parameters below); with density_repr.emissive_intensity > 0 the soot glows at the solver's own temperature. Vulkan only.
        """
        class Box:
            """
            An axis-aligned block: a wall, a floor slab, a crate.
            """
            max: Vector3
            min: Vector3
            def __init__(self) -> None:
                ...
            @property
            def velocity(self) -> Vector3:
                """
                m/s of its surface.
                """
            @velocity.setter
            def velocity(self, arg0: Vector3) -> None:
                ...
        class Collider:
            """
            A capsule from a to b (a == b is a sphere). Set velocity to the body's own motion, or it stands still for the smoke.
            """
            a: Vector3
            b: Vector3
            def __init__(self) -> None:
                ...
            @property
            def radius(self) -> float:
                """
                m
                """
            @radius.setter
            def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def velocity(self) -> Vector3:
                """
                m/s of its surface.
                """
            @velocity.setter
            def velocity(self, arg0: Vector3) -> None:
                ...
        class Source:
            def __init__(self) -> None:
                ...
            @property
            def density(self) -> float:
                """
                Density added per second at the centre.
                """
            @density.setter
            def density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def force(self) -> Vector3:
                """
                N pushed into the air in the ball (of GridSmoke.AIR_DENSITY), spread by the same weight as the rates: the air leaves with this momentum however fast it crosses. A fan, a rotor (thrust T pushes its air with -T along the rotor's axis; the wake is then the solver's), a nozzle. The weight is heaviest at the centre: for a rotor of radius R a ball of about 1.7 R makes momentum theory's far wake, 2 sqrt(T / (2 rho pi R^2)). Give the ball a few air cells (two voxels each) of radius; force inside a collider or a wall is lost.
                """
            @force.setter
            def force(self, arg0: Vector3) -> None:
                ...
            @property
            def fuel(self) -> float:
                """
                Fuel added per second at the centre (0: a smoke source). Unburnt fuel is carried by the air and renders nothing; it burns where the air is hotter than GridSmoke.ignition_temperature, so a cold fuel source needs a spark (any hot source).
                """
            @fuel.setter
            def fuel(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def noise(self) -> float:
                """
                0..1 raggedness of the emission.
                """
            @noise.setter
            def noise(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def position(self) -> Vector3:
                """
                World position (m).
                """
            @position.setter
            def position(self, arg0: Vector3) -> None:
                ...
            @property
            def radius(self) -> float:
                """
                m
                """
            @radius.setter
            def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def temperature(self) -> float:
                """
                Temperature added per second at the centre (buoyancy lifts it).
                """
            @temperature.setter
            def temperature(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def velocity(self) -> Vector3:
                """
                m/s the air at the source is pulled toward. A PULL, not a fan: air crossing the ball faster than about 1 / velocity_blend keeps most of its own speed, so a jet fed this way carries a fraction of the momentum it names. A fan or a rotor is `force`.
                """
            @velocity.setter
            def velocity(self, arg0: Vector3) -> None:
                ...
            @property
            def velocity_blend(self) -> float:
                """
                1/s: how hard it is pulled.
                """
            @velocity_blend.setter
            def velocity_blend(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        AIR_DENSITY: typing.ClassVar[float] = 1.2000000476837158
        AMBIENT_KELVIN: typing.ClassVar[float] = 293.0
        enabled: bool
        @property
        def boundary_fade(self) -> float:
            """
            Share of the box, from each open face inward, over which smoke fades out instead of being cut flat (0 = off).
            """
        @boundary_fade.setter
        def boundary_fade(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def boxes(self) -> list:
            """
            Walls (the first 128 are used). COPIES: assign a whole list.
            """
        @boxes.setter
        def boxes(self, arg1: collections.abc.Iterable) -> None:
            ...
        @property
        def buoyancy(self) -> float:
            """
            m/s^2 per unit temperature.
            """
        @buoyancy.setter
        def buoyancy(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def burn_rate(self) -> float:
            """
            1/s: the share of the fuel that can burn (what the cell's oxygen allows) that burns each second.
            """
        @burn_rate.setter
        def burn_rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def colliders(self) -> list:
            """
            Moving capsules that stir the air (the first 64 are used). COPIES: assign a whole list.
            """
        @colliders.setter
        def colliders(self, arg1: collections.abc.Iterable) -> None:
            ...
        @property
        def cooling(self) -> float:
            """
            1/s, temperature decay. A fire wants about 2: that is where a flame's soot stops glowing and its smoke goes dark (0.9, a smoke plume's, keeps it glowing for metres).
            """
        @cooling.setter
        def cooling(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def damping(self) -> float:
            """
            1/s, drag pulling the air toward the wind.
            """
        @damping.setter
        def damping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def dissipation(self) -> float:
            """
            1/s, density decay.
            """
        @dissipation.setter
        def dissipation(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def expansion(self) -> float:
            """
            Gas released per unit of fuel burned, as a share of the cell's volume: the pressure projection pushes it out of the flame. Needs an open face to go to; leave it 0 in a box closed on every side.
            """
        @expansion.setter
        def expansion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def heat_release(self) -> float:
            """
            Temperature units per unit of fuel burned.
            """
        @heat_release.setter
        def heat_release(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ignition_temperature(self) -> float:
            """
            Temperature units: fuel burns only where the air is hotter than this.
            """
        @ignition_temperature.setter
        def ignition_temperature(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def light_cast_shadow(self) -> bool:
            """
            The fire's lights cast shadows (default True), as a PointLight's cast_shadow: where the device traces rays every lamp's shadow is traced; with shadow maps a lamp gets a map only when it casts shadows.
            """
        @light_cast_shadow.setter
        def light_cast_shadow(self, arg0: bool) -> None:
            ...
        @property
        def light_scale(self) -> float:
            """
            The fire's light on its surroundings, as a share of the physical one (default 1; 0: the fire lights nothing). A glowing field lights the walls, the floor and the smoke round it by itself: its glow is summed over each eighth of the box every frame, and each eighth that glows becomes a point light at the centre of its glow, as strong as the glow radiates, falling off as the inverse square. The lights are the renderer's, never in the scene, and follow the flames a couple of frames late.
            """
        @light_scale.setter
        def light_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def max_speed(self) -> float:
            """
            m/s cap on each component of the air's velocity.
            """
        @max_speed.setter
        def max_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def max_steps_per_frame(self) -> int:
            """
            Beyond this many steps owed in one frame the plume runs slow instead of stalling.
            """
        @max_steps_per_frame.setter
        def max_steps_per_frame(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def oxygen_per_fuel(self) -> float:
            """
            Share of a cell's oxygen one unit of fuel uses: a cell of fresh air burns 1 / oxygen_per_fuel of fuel. Air coming in through an open face is fresh; a closed room's runs out and its fire goes out with fuel left over.
            """
        @oxygen_per_fuel.setter
        def oxygen_per_fuel(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def paused(self) -> bool:
            """
            Hold the solver: no steps while True, and the time that passes is not owed when it resumes. What the field holds stays drawn, frozen; a paused field that holds no smoke costs nothing. A field with no source whose empty air cannot move sleeps by itself; one in eddies (turbulence > 0), or with a solid floor, collider or box in a wind, keeps stepping its empty air, so pause it until its smoke starts (the smoke then starts in the plain wind).
            """
        @paused.setter
        def paused(self, arg0: bool) -> None:
            ...
        @property
        def pressure_iterations(self) -> int:
            ...
        @pressure_iterations.setter
        def pressure_iterations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def sigma(self) -> float:
            """
            Extinction (1/m) of density 1.
            """
        @sigma.setter
        def sigma(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def solid_floor(self) -> bool:
            """
            The bottom face of the box is a wall.
            """
        @solid_floor.setter
        def solid_floor(self, arg0: bool) -> None:
            ...
        @property
        def soot_yield(self) -> float:
            """
            Smoke density per unit of fuel burned.
            """
        @soot_yield.setter
        def soot_yield(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def sources(self) -> list:
            """
            The emitters (the first 16 are used). The getter returns COPIES: assign a whole list (`gs.sources = [s]`) after changing one.
            """
        @sources.setter
        def sources(self, arg1: collections.abc.Iterable) -> None:
            ...
        @property
        def step_dt(self) -> float:
            """
            Fixed solver step (s).
            """
        @step_dt.setter
        def step_dt(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def temperature_scale(self) -> float:
            """
            Kelvin per temperature unit above the ambient (GridSmoke.AMBIENT_KELVIN): the temperature the soot's glow sees.
            """
        @temperature_scale.setter
        def temperature_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def time(self) -> float:
            """
            The solver's clock (s). Set it every frame.
            """
        @time.setter
        def time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def turbulence(self) -> float:
            """
            m/s, rms per axis: the eddies the wind brings (near the ground about a tenth of the wind). They ride the wind and tear a plume; 0 = smooth air.
            """
        @turbulence.setter
        def turbulence(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def turbulence_scale(self) -> float:
            """
            m, the size of those eddies.
            """
        @turbulence_scale.setter
        def turbulence_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def vorticity(self) -> float:
            """
            1/s, confinement strength (0 = off).
            """
        @vorticity.setter
        def vorticity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def weight(self) -> float:
            """
            m/s^2 per unit density (sinks).
            """
        @weight.setter
        def weight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wind(self) -> Vector3:
            """
            m/s, the air outside the box: the box starts with it, air coming in brings it, the drag pulls toward it, and walls and colliders turn it.
            """
        @wind.setter
        def wind(self, arg0: Vector3) -> None:
            ...
    class MeshRepr:
        enabled: bool
        @property
        def lod_fade(self) -> float:
            """
            Metres of soft shrink below lod_far, so the swap cross-dissolves.
            """
        @lod_fade.setter
        def lod_fade(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lod_far(self) -> float:
            """
            Metres beyond which the proxy collapses to zero area and the billboard is expected to take over (BillboardRepr.lod_near). 0 = no LOD.
            """
        @lod_far.setter
        def lod_far(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def near_cull(self) -> float:
            """
            Shrink particles closer than this to the camera; caps how big the nearest one may get. 0 = off.
            """
        @near_cull.setter
        def near_cull(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Ownership:
        """
        Members:
        
          Interop : A foreign device API (CUDA/PhysX) writes the positions. NOT reproducible.
        
          HostRing : The CPU owns the positions; feed them with submit().
        
          Renderer : The GPU owns the positions, written from the closed-form EmitterParams. This is what weather uses.
        """
        HostRing: typing.ClassVar[ParticleField.Ownership]  # value = <Ownership.HostRing: 1>
        Interop: typing.ClassVar[ParticleField.Ownership]  # value = <Ownership.Interop: 0>
        Renderer: typing.ClassVar[ParticleField.Ownership]  # value = <Ownership.Renderer: 2>
        __members__: typing.ClassVar[dict[str, ParticleField.Ownership]]  # value = {'Interop': <Ownership.Interop: 0>, 'HostRing': <Ownership.HostRing: 1>, 'Renderer': <Ownership.Renderer: 2>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    class Spray:
        """
        Water thrown into the air: parcels of drops the renderer throws, moves, lights and draws far to near. `sources` are lines in the world, given afresh every frame (set_sources, or clear_sources and add_source); with an `ocean`, its breaking crests throw too (`crests`). The wind (`wind`, or the ocean's own) has a boundary layer, gusts and turbulence; a parcel leaves as sheets that keep the throw, is torn into drops in `breakup` seconds and carried off, the big drops falling out. It runs by the renderer's frame clock. Make one with ParticleField.create_spray. Vulkan only.
        """
        class Crests:
            """
            What the sea's breaking crests throw.
            """
            enabled: bool
            @property
            def detail(self) -> float:
                """
                m: past this it is drawn finer and thinner, until it is gone.
                """
            @detail.setter
            def detail(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def drops(self) -> float:
                """
                A scale on drop_size.
                """
            @drops.setter
            def drops(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def extent(self) -> float:
                """
                m: the side of the square round the view it looks for them in.
                """
            @extent.setter
            def extent(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def lift(self) -> float:
                """
                m/s, up off the lip of a high crest.
                """
            @lift.setter
            def lift(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def max_per_frame(self) -> int:
                ...
            @max_per_frame.setter
            def max_per_frame(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
                ...
            @property
            def rate(self) -> float:
                """
                Parcels a second from a square metre that breaks in full, in a gale (20 m/s).
                """
            @rate.setter
            def rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def water(self) -> float:
                """
                m^2 each.
                """
            @water.setter
            def water(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        class Shore:
            """
            What the sea throws up where a wave runs into steep rock, a wall or a pile that stands in it: along the line where the drawn water meets it, as a crest lands there, and by how high it stands. Harder in a gully. A beach throws none.
            """
            enabled: bool
            @property
            def detail(self) -> float:
                """
                m: past this it is drawn by fewer, larger parcels.
                """
            @detail.setter
            def detail(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def drops(self) -> float:
                """
                A scale on drop_size.
                """
            @drops.setter
            def drops(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def max_per_frame(self) -> int:
                ...
            @max_per_frame.setter
            def max_per_frame(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
                ...
            @property
            def radius(self) -> float:
                """
                m, a parcel as it leaves.
                """
            @radius.setter
            def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def rate(self) -> float:
                """
                Parcels a second from a metre of rock struck by water that stands 1 m (with the square of that).
                """
            @rate.setter
            def rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def reach(self) -> float:
                """
                How many times as high as it stands the water is thrown.
                """
            @reach.setter
            def reach(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def water(self) -> float:
                """
                m^2 each.
                """
            @water.setter
            def water(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        class Source:
            """
            A line that throws water during one frame.
            """
            b: Vector3
            prev_b: Vector3 | None
            def __init__(self) -> None:
                ...
            @property
            def a(self) -> Vector3:
                """
                The line's ends, world.
                """
            @a.setter
            def a(self, arg0: Vector3) -> None:
                ...
            @property
            def drops(self) -> float:
                """
                A scale on drop_size.
                """
            @drops.setter
            def drops(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def jet_width(self) -> float:
                """
                m
                """
            @jet_width.setter
            def jet_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def life(self) -> float:
                """
                A scale on lifetime.
                """
            @life.setter
            def life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def prev_a(self) -> Vector3 | None:
                """
                ... and a frame ago; None: the same.
                """
            @prev_a.setter
            def prev_a(self, arg0: Vector3 | None) -> None:
                ...
            @property
            def ragged(self) -> float:
                """
                0 an even sheet .. 1 jets and strands.
                """
            @ragged.setter
            def ragged(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def rate(self) -> float:
                """
                Parcels a second, the whole line's.
                """
            @rate.setter
            def rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def spread(self) -> float:
                """
                A share of the speed, thrown any way.
                """
            @spread.setter
            def spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def thickness(self) -> float:
                """
                m: how far from the line they start.
                """
            @thickness.setter
            def thickness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
            @property
            def velocity(self) -> Vector3:
                """
                m/s, world: the throw at a
                """
            @velocity.setter
            def velocity(self, arg0: Vector3) -> None:
                ...
            @property
            def velocity_b(self) -> Vector3:
                """
                ... and at b.
                """
            @velocity_b.setter
            def velocity_b(self, arg0: Vector3) -> None:
                ...
            @property
            def water(self) -> float:
                """
                m^2: the area one parcel's drops hide.
                """
            @water.setter
            def water(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
                ...
        enabled: bool
        def add_source(self, source: ParticleField.Spray.Source) -> None:
            ...
        def clear_sources(self) -> None:
            ...
        def set_panels(self, rows: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
            """
            What stands in the water's way this frame (a sail, a deck, a wall), at most 16 flat pieces, a row each: centre, u and v (from the centre to the middle of two edges), velocity (m/s), three each. What comes against one stays on the side it came from and runs off.
            """
        def set_sources(self, rows: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
            """
            This frame's lines as an (n, 26) array, a row each: a, b, prev_a, prev_b, velocity, velocity_b (three each), rate, water, thickness, spread, ragged, jet_width, drops, life.
            """
        @property
        def breakup(self) -> float:
            """
            s
            """
        @breakup.setter
        def breakup(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def crests(self) -> ParticleField.Spray.Crests:
            ...
        @property
        def drawn_out(self) -> float:
            """
            How far the wind draws fine spray out: radii added to each end of a wisp by half its life.
            """
        @drawn_out.setter
        def drawn_out(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drop_growth(self) -> float:
            """
            m/s, the heavy ones.
            """
        @drop_growth.setter
        def drop_growth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drop_size(self) -> float:
            """
            mm, the median once torn up.
            """
        @drop_size.setter
        def drop_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drop_spread(self) -> float:
            """
            Of its logarithm.
            """
        @drop_spread.setter
        def drop_spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def focus(self) -> Vector3 | None:
            """
            The middle of the light grid, world; None: where the sources are, else ahead of the view.
            """
        @focus.setter
        def focus(self, arg0: Vector3 | None) -> None:
            ...
        @property
        def gravity(self) -> float:
            ...
        @gravity.setter
        def gravity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def gusts(self) -> float:
            """
            A share of the wind.
            """
        @gusts.setter
        def gusts(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lifetime(self) -> float:
            """
            s
            """
        @lifetime.setter
        def lifetime(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def lifetime_jitter(self) -> float:
            ...
        @lifetime_jitter.setter
        def lifetime_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def light_extent(self) -> Vector3:
            """
            m, the grid's sides.
            """
        @light_extent.setter
        def light_extent(self, arg0: Vector3) -> None:
            ...
        @property
        def light_resolution(self) -> int:
            """
            Voxels along the longest side (latched).
            """
        @light_resolution.setter
        def light_resolution(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        @property
        def min_pixels(self) -> float:
            """
            The least a sprite is drawn across.
            """
        @min_pixels.setter
        def min_pixels(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def mist_growth(self) -> float:
            """
            m/s, the fine ones spreading.
            """
        @mist_growth.setter
        def mist_growth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def ocean(self) -> DisplacedMesh:
            """
            The sea it leaves and falls back on; None: water_level.
            """
        @ocean.setter
        def ocean(self, arg0: DisplacedMesh) -> None:
            ...
        @property
        def radius(self) -> float:
            """
            m, a parcel as it leaves.
            """
        @radius.setter
        def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def sheet_size(self) -> float:
            """
            mm: what it leaves as.
            """
        @sheet_size.setter
        def sheet_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def shelter(self) -> float:
            """
            Drag / (1 + shelter x the spray's extinction, 1/m).
            """
        @shelter.setter
        def shelter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def shore(self) -> ParticleField.Spray.Shore:
            ...
        @property
        def shutter(self) -> float:
            """
            s a drop is drawn out over along its way (default 1/250).
            """
        @shutter.setter
        def shutter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def sources(self) -> list[ParticleField.Spray.Source]:
            """
            This frame's lines (a copy: assign the list, or set_sources).
            """
        @sources.setter
        def sources(self, arg1: collections.abc.Sequence[ParticleField.Spray.Source]) -> None:
            ...
        @property
        def turbulence(self) -> float:
            """
            A share of the wind.
            """
        @turbulence.setter
        def turbulence(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def turbulence_length(self) -> float:
            """
            m, the larger swirls.
            """
        @turbulence_length.setter
        def turbulence_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def water_level(self) -> float:
            """
            World y, where there is no ocean.
            """
        @water_level.setter
        def water_level(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wind(self) -> Vector3:
            """
            m/s at 10 m; zero: the ocean's.
            """
        @wind.setter
        def wind(self, arg0: Vector3) -> None:
            ...
    class WSemantic:
        """
        Members:
        
          InvMass : w is PhysX's inverse mass; the radius comes from Config.uniform_radius.
        
          Radius : w IS the world radius (so emitter size_jitter is free per-particle variety).
        """
        InvMass: typing.ClassVar[ParticleField.WSemantic]  # value = <WSemantic.InvMass: 0>
        Radius: typing.ClassVar[ParticleField.WSemantic]  # value = <WSemantic.Radius: 1>
        __members__: typing.ClassVar[dict[str, ParticleField.WSemantic]]  # value = {'InvMass': <WSemantic.InvMass: 0>, 'Radius': <WSemantic.Radius: 1>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    @staticmethod
    def create(config: ParticleField.Config) -> ParticleField:
        """
        Create a field at its FINAL capacity (never resized — see Config.capacity). Raises ValueError on capacity == 0.
        """
    @staticmethod
    def create_grid_smoke(center: Vector3, half_extent: Vector3, resolution: typing.SupportsInt | typing.SupportsIndex = 192) -> ParticleField:
        """
        A field whose density is a smoke solved on the device (see GridSmoke) over the world box center +- half_extent, `resolution` smoke cells per axis over half as many air cells (latched at the first frame; 192 is a good plume, 256 a hero shot at about 0.6 GB). The box, albedo, phase function and the glow's intensity stay in density_repr. Vulkan only.
        """
    @staticmethod
    def create_spray(capacity: typing.SupportsInt | typing.SupportsIndex = 400000) -> ParticleField:
        """
        Water thrown into the air (see Spray): a device-side pool of at most `capacity` parcels of drops, thrown by the lines in spray.sources and by the breaking crests of spray.ocean, torn up and carried by the wind, lit by the sun and the lamps through itself and drawn far to near. Vulkan only.
        """
    def __repr__(self) -> str:
        ...
    def reset_grid_smoke(self) -> None:
        """
        Throw the solved state away (zero density, velocity and pressure) and restart the clock at grid_smoke.time.
        """
    def reset_spray(self) -> None:
        """
        Every parcel gone, and the random streams from the start.
        """
    def set_attributes(self, rgba: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
        """
        Per-particle appearance as (n, 4) float32 (r, g, b, a): rgb is LINEAR HDR radiance in the same domain BillboardRepr.color_hot is authored in, a is reserved for the phase-2 alpha-over opacity. Requires Config.attributes.
        
        WRITE-ONCE by contract, exactly like set_orientations: the device buffer is not ringed, so rewriting it while frames are in flight is a host write to memory the GPU may be reading. A sim that needs colours EVERY frame wants the interop leg — enable_particle_field_interop hands back a second handle for this buffer and the foreign kernel writes it device-to-device.
        
        THROWS on an Ownership.Interop field that is not in host_fallback().
        """
    def set_billboard_repr(self, hot: Color, cool: Color, intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, size_scale: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Draw every live particle as one camera-facing ADDITIVE quad, composited after the upscalers (so it is outside TAA and is NOT exposed by auto-exposure — scale intensity with the scene exposure by hand). Vulkan only.
        """
    def set_density_repr(self, center: Vector3, half_extent: Vector3, sigma_per_particle: typing.SupportsFloat | typing.SupportsIndex, resolution: typing.SupportsInt | typing.SupportsIndex = 128) -> None:
        """
        Scatter the field once per frame into a world-anchored extinction volume every view's froxel pass then samples — the haze a snowfall or a rain curtain adds. `resolution` is LATCHED the frame the volume is allocated. Vulkan only.
        """
    def set_emitter(self, params: ParticleField.EmitterParams) -> None:
        """
        Install the closed-form trajectory the device emitter evaluates. Free to call every frame (O(1) bytes, published as push constants), so animating the wind costs nothing. Raises on a HostRing / Interop field.
        """
    def set_emitter_time(self, time_sec: typing.SupportsFloat | typing.SupportsIndex, dt_sec: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance the emitter to ABSOLUTE time (not a delta): the trajectory is closed form in t, so any t is valid in any order and a capture may seek with no warm-up. dt_sec is the interval the motion vectors are taken over — pass the frame's own delta, or 0 to freeze the field for a still.
        """
    def set_follow_center(self, world_center: Vector3) -> None:
        """
        Move the centre of the toroidal follow box — pass the CAMERA's world position (weather that follows anything else is not weather). Snapped to emitter.follow_snap here; read the snapped point back from follow_center.
        """
    def set_live_count(self, n: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Park a field with 0 (it stays in the scene and costs one entry, and the emit dispatch is skipped) or, on a HostRing field, cap the live prefix.
        """
    def set_mesh_repr(self, geometry: BufferGeometry, material: typing.Any) -> None:
        """
        Draw every live particle as a lit proxy in the G-buffer — ONE indirect draw. `material` also becomes the field's Mesh material, which is what keeps the shading in step. Vulkan only.
        """
    def set_orientations(self, quaternions: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
        """
        Per-particle orientation as (n, 4) float32 quaternions in (x, y, z, w) order. Requires Config.orientations. WRITE-ONCE by contract: the device buffer is not ringed, so this is authored with the field, not animated.
        """
    def submit(self, positions: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], dt: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Point a HostRing field at n positions as an (n, 4) float32 array — xyz plus w, which is the radius under WSemantic.Radius and is the DEAD sentinel when negative under either. One memcpy, no per-particle loop. n > capacity is clamped; also sets the live count. Raises on a Renderer / Interop field. `dt` is the step this submit advanced the pool over, read only by the velocity stretch under Config.host_stable_slots (0 = assume 1/60 s).
        """
    @property
    def billboard_repr(self) -> ParticleField.BillboardRepr:
        ...
    @property
    def capacity(self) -> int:
        ...
    @property
    def config(self) -> ParticleField.Config:
        """
        A COPY of what the field was created with.
        """
    @property
    def density_repr(self) -> ParticleField.DensityRepr:
        ...
    @property
    def emitter(self) -> ParticleField.EmitterParams:
        """
        A COPY of the current parameters — mutate it and hand it back to set_emitter().
        """
    @property
    def emitter_dt(self) -> float:
        ...
    @property
    def emitter_time(self) -> float:
        ...
    @property
    def follow_center(self) -> Vector3:
        """
        The SNAPPED centre — use this, not the raw camera position, to place anything that must agree with the wrap box (above all density_repr.center).
        """
    @property
    def grid_smoke(self) -> ParticleField.GridSmoke:
        """
        The solver's settings, live (a reference, not a copy).
        """
    @property
    def host_fallback(self) -> bool:
        """
        True when an Interop field had to fall back to the host path (this device cannot export memory to a foreign API), which makes submit() legal on it.
        """
    @property
    def live_count(self) -> int:
        ...
    @property
    def mesh_repr(self) -> ParticleField.MeshRepr:
        ...
    @property
    def spray(self) -> ParticleField.Spray:
        """
        The spray's settings, live (a reference, not a copy).
        """
class Pass:
    """
    One step of an EffectComposer chain.
    """
    def set_size(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def clear(self) -> bool:
        """
        Whether the pass clears its target before drawing.
        """
    @clear.setter
    def clear(self, arg0: bool) -> None:
        ...
    @property
    def enabled(self) -> bool:
        """
        A disabled pass is skipped, including its buffer swap.
        """
    @enabled.setter
    def enabled(self, arg0: bool) -> None:
        ...
    @property
    def need_swap(self) -> bool:
        """
        Whether the composer swaps read/write buffers after this pass.
        """
    @need_swap.setter
    def need_swap(self, arg0: bool) -> None:
        ...
    @property
    def render_to_screen(self) -> bool:
        """
        Set by the composer; the composer always ends its chain with its own output pass.
        """
    @render_to_screen.setter
    def render_to_screen(self, arg0: bool) -> None:
        ...
class Passage:
    """
    How something gets over a stream.
    
    Members:
    
      Culvert : A pipe under a road or a walkway.
    
      Bridge
    
      Logs : Split ones, side by side, for a trail.
    """
    Bridge: typing.ClassVar[Passage]  # value = <Passage.Bridge: 1>
    Culvert: typing.ClassVar[Passage]  # value = <Passage.Culvert: 0>
    Logs: typing.ClassVar[Passage]  # value = <Passage.Logs: 2>
    __members__: typing.ClassVar[dict[str, Passage]]  # value = {'Culvert': <Passage.Culvert: 0>, 'Bridge': <Passage.Bridge: 1>, 'Logs': <Passage.Logs: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Path(Curve2):
    auto_close: bool
    current_point: Vector2
    def __init__(self, points: collections.abc.Sequence[Vector2] = []) -> None:
        ...
    def absarc(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, radius: typing.SupportsFloat | typing.SupportsIndex, start_angle: typing.SupportsFloat | typing.SupportsIndex, end_angle: typing.SupportsFloat | typing.SupportsIndex, clockwise: bool = False) -> Path:
        ...
    def bezier_curve_to(self, cp1x: typing.SupportsFloat | typing.SupportsIndex, cp1y: typing.SupportsFloat | typing.SupportsIndex, cp2x: typing.SupportsFloat | typing.SupportsIndex, cp2y: typing.SupportsFloat | typing.SupportsIndex, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> Path:
        ...
    def close_path(self) -> None:
        ...
    def line_to(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> Path:
        ...
    def move_to(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> Path:
        ...
    def quadratic_curve_to(self, cpx: typing.SupportsFloat | typing.SupportsIndex, cpy: typing.SupportsFloat | typing.SupportsIndex, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> Path:
        ...
    def set_from_points(self, points: collections.abc.Sequence[Vector2]) -> Path:
        ...
    def spline_thru(self, points: collections.abc.Sequence[Vector2]) -> Path:
        ...
class PathTracedLidarSensor(Object3D, Sensor):
    """
    Path-traced LIDAR: fires beams through the renderer's own acceleration structure and returns full radiometric hits (position, normal, distance, intensity from the GPU back-scatter BRDF, stable instance id, return number/kind). Vulkan only; render() the scene at least once first so the TLAS exists.
    
    `params` (a threepp.LidarParams, mutated in place) exposes the whole LIDAR equation: max/min range, laser power, reference range, detector threshold, atmospheric extinction, multi-return through transmissive surfaces, beam divergence sampling, a dedicated water-column/dust medium, and the paired clean/degraded trace (see LidarParams).
    
    Beam convention matches DepthSensor: beams leave along the sensor's LOCAL -Z, and look_at() honours it -- look_at(target) turns the beams toward the target, exactly as it would for a camera. (Older releases aimed local +Z at the target instead; mirror-point workarounds now aim backwards.)
    """
    @typing.overload
    def __init__(self, h_res: typing.SupportsInt | typing.SupportsIndex, v_res: typing.SupportsInt | typing.SupportsIndex, max_range: typing.SupportsFloat | typing.SupportsIndex = 100.0) -> None:
        """
        Dense grid: h_res x v_res beams over the full sphere (debug / ground truth).
        """
    @typing.overload
    def __init__(self, model: LidarModel, max_range: typing.SupportsFloat | typing.SupportsIndex = 100.0) -> None:
        """
        Real-sensor beam pattern, e.g. LidarModel.vlp16() / os1_64().
        """
    @typing.overload
    def __init__(self, fov_y: typing.SupportsFloat | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex, max_range: typing.SupportsFloat | typing.SupportsIndex = 100.0) -> None:
        """
        Depth-camera mode: a pinhole grid down local -Z, same mounting as DepthSensor.
        """
    def scan(self, renderer: VulkanRenderer) -> dict:
        """
        One scan from the current pose -> dict of numpy arrays keyed position (N,3), normal (N,3), distance, intensity, instance_id, return_no, return_kind (all length N = beams x samples_per_beam x max_returns; return_no > 0 is the 'real return' predicate). Adds key 'clean' when params.paired_clean_trace is set. Call after render(); never during it.
        """
    @property
    def beam_count(self) -> int:
        ...
    @property
    def noise(self) -> RangeNoiseModel:
        """
        Seeded RangeNoiseModel applied along each beam (default zero model: the tracer's own range is already physical). Same replay contract as DepthSensor.noise.
        """
    @noise.setter
    def noise(self, arg0: RangeNoiseModel) -> None:
        ...
    @property
    def params(self) -> LidarParams:
        """
        LidarParams, live-tweakable between scans; mutate in place.
        """
    @params.setter
    def params(self, arg0: LidarParams) -> None:
        ...
class PerspectiveCamera(Camera):
    def __init__(self, fov: typing.SupportsFloat | typing.SupportsIndex = 60.0, aspect: typing.SupportsFloat | typing.SupportsIndex = 1.0, near: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612, far: typing.SupportsFloat | typing.SupportsIndex = 2000.0) -> None:
        ...
    def clear_view_offset(self) -> None:
        """
        Back to the whole frustum (three.js's clearViewOffset).
        """
    def get_focal_length(self) -> float:
        ...
    def set_focal_length(self, focal_length: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_view_offset(self, full_width: typing.SupportsFloat | typing.SupportsIndex, full_height: typing.SupportsFloat | typing.SupportsIndex, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, width: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Render the window (x, y, width, height) of a full_width x full_height picture with this camera's frustum: tiles of one large picture, or a multi-monitor wall (three.js's setViewOffset). Updates the projection matrix.
        """
    def update_projection_matrix(self) -> None:
        ...
    @property
    def aspect(self) -> float:
        ...
    @aspect.setter
    def aspect(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def film_gauge(self) -> float:
        ...
    @film_gauge.setter
    def film_gauge(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def film_offset(self) -> float:
        ...
    @film_offset.setter
    def film_offset(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def focus(self) -> float:
        ...
    @focus.setter
    def focus(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def fov(self) -> float:
        ...
    @fov.setter
    def fov(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class PhysxGpuBatch:
    """
    Batched GPU-resident state I/O over many reduced-coordinate articulations in one direct-GPU scene. The read_*/write_* methods take a torch CUDA tensor (validated for cuda/float32/contiguous/correct-size) and move ALL robots' state in one call with no CPU readback; *_host variants stage through numpy for debugging. All articulations in a batch must share a DOF count. Requires PhysxWorld(direct_gpu=True) and finalized articulations.
    """
    def __init__(self, world: PhysxWorld, articulations: collections.abc.Iterable) -> None:
        """
        world must be created with direct_gpu=True and outlive this batch.
        """
    def gpu_indices(self) -> numpy.typing.NDArray[numpy.uint32]:
        """
        The K articulation GPU indices as a uint32 numpy array (upload once to build subset-index buffers for resets).
        """
    def read_joint_pos(self, tensor: typing.Any) -> None:
        """
        Fill the [n, max_dofs] float32 cuda tensor with joint positions.
        """
    def read_joint_pos_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_joint_vel(self, tensor: typing.Any) -> None:
        """
        Fill the [n, max_dofs] float32 cuda tensor with joint velocities.
        """
    def read_joint_vel_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_link_angvel(self, tensor: typing.Any) -> None:
        """
        Fill the [n, max_links*3] float32 cuda tensor with per-link angular velocities (world frame).
        """
    def read_link_angvel_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_link_linvel(self, tensor: typing.Any) -> None:
        """
        Fill the [n, max_links*3] float32 cuda tensor with per-link linear velocities (world frame).
        """
    def read_link_linvel_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_link_pose(self, tensor: typing.Any) -> None:
        """
        Fill the [n, max_links*7] float32 cuda tensor with per-link poses [qx,qy,qz,qw,px,py,pz].
        """
    def read_link_pose_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_root_angvel(self, tensor: typing.Any) -> None:
        """
        Fill the [n, 3] float32 cuda tensor with root angular velocity.
        """
    def read_root_angvel_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_root_linvel(self, tensor: typing.Any) -> None:
        """
        Fill the [n, 3] float32 cuda tensor with root linear velocity.
        """
    def read_root_linvel_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def read_root_pose(self, tensor: typing.Any) -> None:
        """
        Fill the [n, 7] float32 cuda tensor with root pose [qx,qy,qz,qw,px,py,pz].
        """
    def read_root_pose_host(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance every articulation one substep on the GPU (no binding sync). Releases the GIL while stepping.
        """
    def write_joint_force(self, tensor: typing.Any) -> None:
        """
        Apply per-DOF joint forces/torques (effort control) from the [n, max_dofs] float32 cuda tensor. Re-apply each step (forces don't persist). Use for force-controlled joints.
        """
    def write_joint_pos(self, tensor: typing.Any) -> None:
        """
        Overwrite ALL joints' positions from the [n, max_dofs] float32 cuda tensor (full-batch reset).
        """
    def write_joint_target_pos(self, tensor: typing.Any) -> None:
        """
        Set all joints' PD position targets from the [n, max_dofs] float32 cuda tensor.
        """
    def write_joint_target_vel(self, tensor: typing.Any) -> None:
        """
        Set all joints' PD velocity targets from the [n, max_dofs] float32 cuda tensor.
        """
    def write_joint_vel(self, tensor: typing.Any) -> None:
        """
        Overwrite ALL joints' velocities from the [n, max_dofs] float32 cuda tensor (full-batch reset).
        """
    def write_link_force(self, tensor: typing.Any) -> None:
        """
        Apply an external force (N) to every link, from the [n, max_links, 3] float32 cuda tensor, in WORLD coordinates at each link's centre of mass. This is the only way to push a batched robot: ArticulationLink.add_force is a CPU-path call and PhysX rejects it outright under direct-GPU. Forces are consumed by the next step and cleared, so re-apply every substep you want them to act on — a random shove is one substep of impulse/dt on the base link.
        """
    def write_link_torque(self, tensor: typing.Any) -> None:
        """
        Apply an external torque (N*m) to every link, from the [n, max_links, 3] float32 cuda tensor, in WORLD coordinates. Cleared after each step, like write_link_force.
        """
    def write_subset_joint_pos(self, src: typing.Any, indices: typing.Any) -> None:
        ...
    def write_subset_joint_vel(self, src: typing.Any, indices: typing.Any) -> None:
        ...
    def write_subset_root_angvel(self, src: typing.Any, indices: typing.Any) -> None:
        ...
    def write_subset_root_linvel(self, src: typing.Any, indices: typing.Any) -> None:
        ...
    def write_subset_root_pose(self, src: typing.Any, indices: typing.Any) -> None:
        ...
    @property
    def count(self) -> int:
        ...
    @property
    def max_dofs(self) -> int:
        ...
    @property
    def max_links(self) -> int:
        ...
class PhysxMaterial:
    """
    A contact material (surface friction + restitution). Create via world.create_material(...), pass to add_link/add/add_static. The static_friction / dynamic_friction / restitution properties are mutable at runtime — re-roll them each reset for per-env friction domain randomization (a key sim-to-real robustness lever).
    """
    def set(self, static_friction: typing.SupportsFloat | typing.SupportsIndex, dynamic_friction: typing.SupportsFloat | typing.SupportsIndex, restitution: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Set all three coefficients at once (the domain-randomization hot path).
        """
    @property
    def dynamic_friction(self) -> float:
        ...
    @dynamic_friction.setter
    def dynamic_friction(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def restitution(self) -> float:
        ...
    @restitution.setter
    def restitution(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def static_friction(self) -> float:
        ...
    @static_friction.setter
    def static_friction(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class PhysxSoftBodyMaterial:
    """
    A deformable-volume material: Young's modulus (Pa), Poisson's ratio and surface friction. Create via world.create_soft_body_material(...) and pass the SAME handle to every add_soft_body that shares it — PhysX keeps one PxMaterial per call otherwise. Not interchangeable with PhysxMaterial (rigid bodies use a different PhysX type).
    """
    @property
    def damping(self) -> float:
        ...
    @damping.setter
    def damping(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def dynamic_friction(self) -> float:
        ...
    @dynamic_friction.setter
    def dynamic_friction(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def poisson(self) -> float:
        ...
    @poisson.setter
    def poisson(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def young(self) -> float:
        ...
    @young.setter
    def young(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class PhysxVehicle:
    """
    A drivable 4-wheel vehicle (PxVehicle2 direct drive) in a PhysxWorld. Feed it throttle/brake/steer each frame and copy its chassis + wheel poses onto your visuals; it advances itself inside world.step(dt). Valid only while its world lives. Wheel indices: 0=front-right, 1=front-left, 2=rear-right, 3=rear-left.
    """
    class Gear:
        """
        Members:
        
          REVERSE
        
          NEUTRAL
        
          FORWARD
        """
        FORWARD: typing.ClassVar[PhysxVehicle.Gear]  # value = <Gear.FORWARD: 2>
        NEUTRAL: typing.ClassVar[PhysxVehicle.Gear]  # value = <Gear.NEUTRAL: 1>
        REVERSE: typing.ClassVar[PhysxVehicle.Gear]  # value = <Gear.REVERSE: 0>
        __members__: typing.ClassVar[dict[str, PhysxVehicle.Gear]]  # value = {'REVERSE': <Gear.REVERSE: 0>, 'NEUTRAL': <Gear.NEUTRAL: 1>, 'FORWARD': <Gear.FORWARD: 2>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    @staticmethod
    def add_forces_at_pos(vehicles: collections.abc.Sequence[PhysxVehicle], forces: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
        """
        add_force_at_pos for a field of vehicles in one call: forces[k, j] = (force xyz, world point xyz), the j-th force on vehicles[k], applied in that order. A row whose force is zero is skipped (pad the K slots with zeros).
        """
    @staticmethod
    def read_states(vehicles: collections.abc.Sequence[PhysxVehicle]) -> numpy.typing.NDArray[numpy.float64]:
        """
        Every vehicle's readouts in one call: an (N, 67) float64 array, one row per vehicle in list order. Columns 0-2 the chassis position, 3-6 its quaternion (x, y, z, w), then 15 per wheel (wheel i at 7 + 15 i): its local position (3) and quaternion (4) as wheel_local_pose, wheel_rotation_angle, wheel_grounded (1.0 / 0.0), suspension_jounce, suspension_jounce_speed, wheel_angular_speed, suspension_force, tire_longitudinal_slip, tire_lateral_slip. The same values the per-wheel getters return (each read whether the wheel is grounded or not).
        """
    @staticmethod
    def write_commands(vehicles: collections.abc.Sequence[PhysxVehicle], cmds: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
        """
        A field of vehicles' commands in one call: cmds is (len(vehicles), 20) float64, row k for vehicles[k]: [steer, throttle, brake, gear], then 4 per wheel (wheel i at 4 + 4 i): [on, torque, dtorque_domega, omega_ref]. Per vehicle, in this order: set_steer, set_throttle, per wheel set_wheel_external_torque(i, torque, dtorque_domega, omega_ref) where on is nonzero and clear_wheel_external_torque(i) where it is 0, set_brake, and gear = Gear(int(gear)) (0 REVERSE, 1 NEUTRAL, 2 FORWARD). The same stores the per-vehicle setters make.
        """
    def __init__(self, world: PhysxWorld, chassis_width: typing.SupportsFloat | typing.SupportsIndex = 1.9500000476837158, chassis_height: typing.SupportsFloat | typing.SupportsIndex = 1.399999976158142, chassis_length: typing.SupportsFloat | typing.SupportsIndex = 4.400000095367432, chassis_mass: typing.SupportsFloat | typing.SupportsIndex = 1500.0, wheelbase: typing.SupportsFloat | typing.SupportsIndex = 2.6600000858306885, track_width: typing.SupportsFloat | typing.SupportsIndex = 1.649999976158142, wheel_radius: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, wheel_half_width: typing.SupportsFloat | typing.SupportsIndex = 0.15000000596046448, wheel_mass: typing.SupportsFloat | typing.SupportsIndex = 25.0, driven_wheels: typing.Annotated[collections.abc.Sequence[bool], "FixedSize(4)"] = [True, True, True, True], max_throttle_torque: typing.SupportsFloat | typing.SupportsIndex = 1500.0, max_brake_torque: typing.SupportsFloat | typing.SupportsIndex = 5000.0, max_steer_angle: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579, tire_friction: typing.SupportsFloat | typing.SupportsIndex = 2.0, longitudinal_stiffness: typing.SupportsFloat | typing.SupportsIndex = 100000.0, lateral_stiffness: typing.SupportsFloat | typing.SupportsIndex = 80000.0, suspension_travel: typing.SupportsFloat | typing.SupportsIndex = 0.30000001192092896, suspension_stiffness: typing.SupportsFloat | typing.SupportsIndex = 35000.0, suspension_damping: typing.SupportsFloat | typing.SupportsIndex = 4500.0, suspension_attachment_y: typing.SupportsFloat | typing.SupportsIndex = -0.4000000059604645, wheel_damping_rate: typing.SupportsFloat | typing.SupportsIndex = 1.5, engine_brake_torque: typing.SupportsFloat | typing.SupportsIndex = 0.0, engine_brake_idle_speed: typing.SupportsFloat | typing.SupportsIndex = 1.5, position: Vector3 = ..., rotation: Quaternion = ..., wheels_hit_other_vehicles: bool = False, wheel_shapes: bool = False, tire_force_height: typing.SupportsFloat | typing.SupportsIndex = -1.0, anti_roll_front: typing.SupportsFloat | typing.SupportsIndex = 0.0, anti_roll_rear: typing.SupportsFloat | typing.SupportsIndex = 0.0, chassis_linear_damping: typing.SupportsFloat | typing.SupportsIndex = 0.10000000149011612, chassis_angular_damping: typing.SupportsFloat | typing.SupportsIndex = 0.5, chassis_inertia: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] | None = None) -> None:
        """
        Spawn a vehicle in `world`. Defaults are the Range Rover Evoque tuning of the C++ demo: 4WD direct drive, tire_friction 2.0 (dry asphalt). Dimensions are the chassis box PhysX simulates — match them to whatever body you draw on top. driven_wheels selects which wheels take throttle torque, in wheel-index order. engine_brake_torque (N m on each driven wheel, 0 = none) is the engine's drag with the throttle released: see the engine_brake_torque property. The wheels find road through every vehicle's chassis (chassis still collide with chassis): wheels_hit_other_vehicles=True lets them stand on another car's roof, which throws a car whose wheel comes over one. wheel_shapes=True makes each wheel a collision cylinder (wheel_radius x 2 wheel_half_width, on its suspension and steer pose every step) that collides with OTHER vehicles' wheels and chassis only: never the ground or any static, prop or trigger, invisible to every scene query, frictionless, and adding no mass or inertia. A contact watcher on the chassis hears its contacts. Off (the default), wheels pass through other cars. tire_force_height (m over the contact patch; negative = PhysX's own point, the wheel's centre at full compression) is where the tyre forces act on the chassis: the roll centre, 0.1-0.3 for a long-travel car whose centre of mass sits under PhysX's point (it would lean into turns). anti_roll_front / anti_roll_rear (N/m of jounce difference across the axle, 0 = none) are PhysX's anti-roll bars. chassis_linear_damping / chassis_angular_damping are the chassis actor's own (1/s; linear is a drag of mass * damping * speed). chassis_inertia (kg m^2 about the chassis' x, y, z through its centre of mass; None = the box's) sets the moments of inertia apart from the collider box.
        """
    def add_force_at_pos(self, force: Vector3, world_pos: Vector3) -> None:
        """
        Apply a continuous force (N) to the chassis at a world-space point — the way to add something PhysX's vehicle knows nothing about, e.g. the bulldozing drag of a wheel ploughing through soil. Consumed by the next step().
        """
    def associate(self, node: typing.Any) -> None:
        """
        Let sensors attached at or under `node` (e.g. an Imu on the car's visual group) resolve to the chassis body, so world.register_sensor accepts them. The node is not moved by the simulation; keep copying position/quaternion onto it.
        """
    def clear_road_override(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Give this wheel back to the scene query (the rigid fallback).
        """
    def clear_wheel_external_torque(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Stop adding an external torque to this wheel's spin.
        """
    def respawn(self, position: Vector3, rotation: Quaternion = ...) -> None:
        """
        Teleport the chassis and kill its velocities (the wheels keep spinning down on their own). The suspension re-settles over the next few steps.
        """
    def road_override_active(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> bool:
        ...
    def set_brake(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Brake, 0..1 (all four wheels).
        """
    def set_road_override(self, wheel: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex, mu: typing.SupportsFloat | typing.SupportsIndex, v_road: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Hand this wheel's suspension a road of your own instead of what the PhysX scene query found: a horizontal plane at world y=`height` with friction `mu`. Set it per wheel, per frame, from whatever ground model you own — e.g. terrain grade minus the soil's equilibrium sinkage, so the wheel rides IN the ground by exactly the sinkage the load dictates, with mu from Mohr-Coulomb rather than the tire_friction ceiling. On a road PROFILE also pass `v_road`, the surface's vertical velocity under the wheel (v * slope, m/s, +up) — it reaches the tire slip terms. NOTE (probe-verified, PhysX 5.x): the suspension damper IGNORES it and still measures against a static plane, so suspension_force() reads biased low by damping*v_road on grades while the limit constraint quietly carries the difference; see the header for why compensating externally makes it worse. Everything else about the vehicle is untouched.
        """
    def set_steer(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Steer, -1..1 (front wheels; 1 = max_steer_angle to the right).
        """
    def set_throttle(self, value: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Throttle, 0..1. Direct drive: torque straight to the driven wheels.
        """
    def set_wheel_external_torque(self, wheel: typing.SupportsInt | typing.SupportsIndex, torque: typing.SupportsFloat | typing.SupportsIndex, dtorque_domega: typing.SupportsFloat | typing.SupportsIndex = 0.0, omega_ref: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Add an external torque (N m) to this wheel's spin, every substep, in the wheel_angular_speed() sign convention (resisting a forward-spinning wheel = negative): torque + dtorque_domega * (omega - omega_ref), the soil's answer linearised around the spin it was measured at (dtorque_domega <= 0). With set_road_override(..., mu=0) the tire itself develops nothing, so a ground model that owns the whole contact applies its horizontal force with add_force_at_pos and its moment about the axle here. Sticky-tire states are held off while it is set. CAVEAT: with neither throttle nor brake on, PhysX free-rolls the wheel (spin from ground speed) and ignores the torque.
        """
    def suspension_force(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Wheel load (N): the magnitude of the suspension force this wheel puts into the chassis. On level ground the four sum to the chassis weight and redistribute under braking/cornering — this is the W a soil model wants for sinkage and grip.
        """
    def suspension_jounce(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Suspension compression (m): 0 = full droop, suspension_travel = bottomed out.
        """
    def suspension_jounce_speed(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Compression rate (m/s) — spikes on landings and curb strikes.
        """
    def tire_lateral_slip(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Lateral slip (≈ tan of the slip angle; 0.1 ≈ 6° of drift).
        """
    def tire_longitudinal_slip(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Longitudinal slip ratio: 0 = pure rolling, +1 = the wheel spinning up under a stationary car, -1 = locked. The wheelspin readout.
        """
    def wheel_angular_speed(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Wheel spin rate (rad/s).
        """
    def wheel_grounded(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> bool:
        """
        True while this wheel has ground within suspension reach.
        """
    def wheel_local_pose(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> tuple[Vector3, Quaternion]:
        """
        (position, quaternion) of the wheel in CHASSIS space — steer, suspension travel and spin included. Put your wheel visual under the chassis group and assign both.
        """
    def wheel_rotation_angle(self, wheel: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        Wheel spin angle (radians, wrapped to ±2π).
        """
    @property
    def engine_brake_torque(self) -> float:
        """
        Engine braking: a brake torque (N m) on each driven wheel while the throttle is released and the gear is not NEUTRAL. Direct drive has no engine, so without it only the chassis' damping slows a coasting car, and down a grade it gathers speed until the brake. None of it below engine_brake_idle_speed (an engine at idle does not brake, and a car let go on a grade still rolls away), all of it from twice that. 0 = none (the default). May be set under way: a lower gear is more of it.
        """
    @engine_brake_torque.setter
    def engine_brake_torque(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def forward_speed(self) -> float:
        """
        Speed along the chassis forward axis (m/s); negative in reverse.
        """
    @property
    def gear(self) -> PhysxVehicle.Gear:
        """
        Gear.FORWARD / Gear.NEUTRAL / Gear.REVERSE. Direct drive has no gearbox — this only picks the sign of the drive torque.
        """
    @gear.setter
    def gear(self, arg1: PhysxVehicle.Gear) -> None:
        ...
    @property
    def position(self) -> Vector3:
        """
        Chassis center, world space. Copy onto your visual each frame.
        """
    @property
    def quaternion(self) -> Quaternion:
        ...
    @property
    def wheel_shapes(self) -> bool:
        """
        Whether this vehicle's wheels are collision shapes against other vehicles (the constructor's argument; False by default).
        """
    @property
    def wheels_hit_other_vehicles(self) -> bool:
        """
        Whether this vehicle's wheels take another vehicle's chassis for road (the constructor's argument; False by default).
        """
class PhysxWorld:
    """
    A PhysX rigid-body world wired to the threepp scene graph. Add meshes as bodies, then call step(dt) each frame; every bound mesh's position/quaternion follows the simulation. Pure CPU — no canvas or renderer required.
    """
    def __init__(self, gravity: Vector3 = ..., fixed_timestep: typing.SupportsFloat | typing.SupportsIndex = 0.01666666753590107, max_substeps: typing.SupportsInt | typing.SupportsIndex = 4, num_threads: typing.SupportsInt | typing.SupportsIndex = 2, gpu_dynamics: bool = False, direct_gpu: bool = False, tgs_pcm: bool = False, cuda_context: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        """
        gpu_dynamics requires a CUDA GPU (needed for soft bodies). direct_gpu also enables the PhysX direct-GPU API for batched GPU-resident articulation state I/O (PhysxGpuBatch) — the basis for GPU vectorized RL. Under direct_gpu the per-actor CPU getters and the binding-sync step() are NOT valid. tgs_pcm makes a CPU world use the TGS solver + PCM + stabilization (the GPU path always does) so its contact model MATCHES a GPU-trained policy for sim-to-sim deploy. cuda_context (an existing CUcontext as an int, e.g. torch's primary context) makes PhysX share that context instead of creating its own — required to mix PhysX GPU work with the framework's cuBLAS/cuDNN on the same device.
        """
    def add(self, mesh: Mesh, density: typing.SupportsFloat | typing.SupportsIndex = 1000.0, material: typing.Any = None) -> RigidBody:
        """
        Add a dynamic body whose shape is inferred from the mesh's Box/Sphere/Capsule geometry; the mesh is bound so it follows the sim. `material` (from create_material) overrides the contact friction/restitution. Returns a RigidBody.
        """
    def add_collider_boxes(self, object: typing.Any, boxes: collections.abc.Sequence[ColliderBox], dynamic: bool = False, material: typing.Any = None) -> RigidBody:
        """
        Add one body of ColliderBoxes that are in the object's frame, e.g. create_pallet() and pallet_colliders() of the same arguments. A dynamic one has the mass of the boxes' densities and moves the object. Returns a RigidBody.
        """
    def add_dynamic_convex(self, mesh: Mesh, density: typing.SupportsFloat | typing.SupportsIndex = 1000.0) -> RigidBody:
        """
        Add a dynamic body as the convex hull of the mesh's vertices (arbitrary shapes).
        """
    def add_factory_hall(self, hall: FactoryHall, material: typing.Any = None) -> typing.Any:
        """
        Add a FactoryHall where it stands, as one static RigidBody: floor, walls, roof, steel and lamps. A gate that is open can be driven through. Do not move the hall afterwards.
        """
    def add_instanced(self, mesh: InstancedMesh, density: typing.SupportsFloat | typing.SupportsIndex = 1000.0) -> list[RigidBody]:
        """
        Add one dynamic body per instance of an InstancedMesh. Returns a list of RigidBody.
        """
    def add_pallet_rack(self, rack: PalletRack, loose: bool = False, material: typing.Any = None) -> tuple[RigidBody, list[RigidBody | None]]:
        """
        Add a PalletRack where it stands. Returns (steel, pallets): one static body, and a body or None for each of rack.places. With loose, a pallet and its goods are one dynamic body that moves the rack's meshes, asleep until something touches it; without, it is static. Do not move the rack afterwards.
        """
    def add_rock(self, rock: Rock, object: typing.Any, dynamic: bool = False, material: typing.Any = None) -> RigidBody:
        """
        Add a body for a Rock where `object`, e.g. create_rock(rock), shows it. A static one has the rock's triangles. A dynamic one is its convex hull with the mass of its stone, and moves the object. A rock reaches below its origin: lift one that is to lie on the ground by -rock.min.y.
        """
    def add_rocks(self, rock: Rock, mesh: InstancedMesh, dynamic: bool = False, material: typing.Any = None) -> list[RigidBody | None]:
        """
        add_rock for every instance of an InstancedMesh that draws one of the rock's levels, as a list. An instance scaled to nothing has None, and cannot be dynamic.
        """
    def add_soft_body(self, mesh: Mesh, material: typing.Any = None, voxel_resolution: typing.SupportsInt | typing.SupportsIndex = 10, solver_iterations: typing.SupportsInt | typing.SupportsIndex = 20, self_collision: bool = False, cache_key: str = '', mass: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> SoftBody:
        """
        Cook `mesh` into a deformable volume and add it. Requires PhysxWorld(gpu_dynamics=True). The mesh's world matrix is baked into the cooked geometry and its local transform reset, so place the mesh first, then add it. voxel_resolution sets the SIMULATION mesh detail (higher = finer and slower); the collision mesh is conforming and follows the surface. cache_key reuses the (expensive) cook and per-vertex binding across every body built from the same source geometry at the same voxel_resolution — pass the model's filename to pay the cook once per species. mass in kg; 0 keeps the unit-density mass from the tet volume. Returns a SoftBody handle; the world owns the body.
        """
    def add_static(self, mesh: Mesh, material: typing.Any = None) -> RigidBody:
        """
        Add a static collider inferred from the mesh's Box/Sphere/Capsule geometry. `material` (from create_material) sets its friction/restitution — e.g. a grippy floor.
        """
    def add_static_heightfield(self, heights: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], cell: typing.SupportsFloat | typing.SupportsIndex, origin: Vector3, thickness: typing.SupportsFloat | typing.SupportsIndex = 0.5, up_axis: str = 'z') -> RigidBody:
        """
        Add a 2.5D height field as a static collider, in a Z-UP world, or a Y-UP one with up_axis='y'.
        
        `heights` is a 2-D float32/float64 array of shape (ny, nx): ROWS ARE Y. heights[iy, ix] is the surface z at world (origin.x + ix*cell, origin.y + iy*cell), with `cell` the sample spacing in metres, the same in x and y. A (nx, ny) grid indexed the other way round must be passed transposed. With up_axis='y' (threepp's scene convention, and PhysxVehicle's: a Y-up vehicle falls straight through a Z-up field) ROWS ARE Z instead: heights[iz, ix] is the surface y at world (origin.x + ix*cell, origin.z + iz*cell). Heights are quantised to int16 against the field's own z range (0.6 mm for a 20 m range), and a non-finite sample is pinned to the field's floor rather than poisoning the whole grid.
        
        Use this instead of add_static_trimesh wherever the collider is terrain: a height field cannot represent a HOLE or a near-vertical SPIKE, which is what a marching-cubes bake of a scan is full of, and it costs ~4 bytes a sample against ~100 for the same surface as triangles.
        
        `thickness` is how deep below the surface the field is meant to stay solid. PhysX 5 has no such knob (PxHeightFieldDesc::thickness was a PhysX 3 field) and a height field is a surface, not a volume: measured, a 4 cm ball at 6 m/s tunnels through it exactly as it tunnels through the same surface as a trimesh. Nothing tunnels while the body's diameter exceeds its per-substep travel. The argument is accepted and validated (> 0) but PhysX cannot honour it.
        
        Returns a RigidBody; the world owns the actor.
        """
    def add_static_trimesh(self, mesh: Mesh) -> RigidBody:
        """
        Add a static collider matching the mesh triangles exactly (static/kinematic only).
        """
    def add_static_trimesh_tree(self, root: typing.Any) -> list[RigidBody]:
        """
        Add every Mesh under `root` as its own static trimesh collider — e.g. turn an imported glTF environment straight into collision geometry. Returns a list.
        """
    def add_warehouse(self, warehouse: Warehouse, loose: bool = False, material: typing.Any = None) -> tuple[RigidBody, list[RigidBody | None], list[RigidBody | None]]:
        """
        Add a Warehouse where it stands. Returns (building, pallets, staged): one static body for all that is fixed, and a body or None for each of warehouse.racks.places and of warehouse.staged. With loose, a pallet and its goods are one dynamic body, as in add_pallet_rack. Do not move the warehouse afterwards.
        """
    def close(self) -> None:
        """
        Remove every substep callback registered from Python. A callback that captures a body (or anything holding one) ties the world to itself through C++, where the garbage collector cannot see it, and PhysX allows one world per process: close() breaks that tie, so the world is destroyed with the last reference to it and to its handles (bodies, articulations, joints). The world itself stays usable.
        """
    def create_articulation(self, fixed_base: bool = False, solver_position_iterations: typing.SupportsInt | typing.SupportsIndex = 8, disable_self_collision: bool = False, drive_limits_are_forces: bool = False) -> Articulation:
        """
        Create a reduced-coordinate articulation (robot). fixed_base pins the root to the world (use for arms; leave false for free-floating bodies like a walking robot). drive_limits_are_forces makes every joint's max_force a torque cap instead of PhysX's per-substep impulse cap (default False keeps existing checkpoints' plant unchanged). Add links, then call finalize().
        """
    def create_material(self, static_friction: typing.SupportsFloat | typing.SupportsIndex = 0.5, dynamic_friction: typing.SupportsFloat | typing.SupportsIndex = 0.5, restitution: typing.SupportsFloat | typing.SupportsIndex = 0.0, friction_combine: str = 'average', restitution_combine: str = 'average') -> PhysxMaterial:
        """
        Create a contact material. Defaults: friction 0.5/0.5, restitution 0 (no bounce — right for feet/locomotion, unlike the world's shared 0.2 default). combine modes ('average'|'min'|'multiply'|'max') control how two contacting materials' coefficients mix — use 'min' so a clean material governs a contact against a different one. The returned PhysxMaterial is mutable (per-env friction randomization). Keeps the world alive.
        """
    def create_soft_body_material(self, young: typing.SupportsFloat | typing.SupportsIndex = 1000000.0, poisson: typing.SupportsFloat | typing.SupportsIndex = 0.44999998807907104, friction: typing.SupportsFloat | typing.SupportsIndex = 0.5, damping: typing.Any = None) -> PhysxSoftBodyMaterial:
        """
        Create a deformable-volume material (Young's modulus Pa, Poisson's ratio, surface friction). Requires gpu_dynamics=True. Create ONE and share it across every add_soft_body that uses the same flesh — each call allocates a PxMaterial that lives until the world dies.
        """
    def load_articulation(self, path: os.PathLike | str | bytes, fixed_base: bool = False, base_position: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] = [0.0, 0.0, 0.0], default_density: typing.SupportsFloat | typing.SupportsIndex = 1000.0, stiffness: typing.SupportsFloat | typing.SupportsIndex = 0.0, damping: typing.SupportsFloat | typing.SupportsIndex = 0.0, max_force: typing.SupportsFloat | typing.SupportsIndex = 1000000.0, self_collision: bool = False, solver_position_iterations: typing.SupportsInt | typing.SupportsIndex = 12, render_visuals: bool = True, scale: typing.SupportsFloat | typing.SupportsIndex = 1.0, args: collections.abc.Mapping[str, str] = {}, drive_limits_are_forces: bool = False) -> tuple[Articulation, list[Mesh], list[str]]:
        """
        Import a URDF/xacro as a finalized Articulation (one shared parser with the C++ URDFLoader — xacro supported). Returns (articulation, meshes, joint_names): the collider meshes are bound to the sim (add them to a scene to render), joint_names lists the actuated joints in drive-target order. Per-link handles are on the articulation itself: articulation.link('tool_link_name') resolves every URDF link name to its ArticulationLink (for add_force on a tool link, per-link poses...). Collision is primitive or convex hull, mass from <inertial> (else default_density x volume); a link on a fixed joint is one body with its parent, which gets its collider, mass and visual. stiffness/damping/max_force set a PD drive on every joint. scale reinterprets the file's length units (a millimetre URDF in a metre world is 0.001) - shapes, joint frames and prismatic limits are built scaled, masses stay as authored, and a prismatic DOF then reads and drives in the SCALED units. `args` are xacro argument overrides, the same name:=value pairs the xacro CLI takes - a parameterised description built without them expands to the FILE's defaults, which for many robots names config paths that do not exist.
        """
    def load_usd_articulation(self, path: os.PathLike | str | bytes, fixed_base: bool | None = None, self_collision: bool | None = None, solver_position_iterations: typing.SupportsInt | typing.SupportsIndex | None = None, stiffness: typing.SupportsFloat | typing.SupportsIndex | None = None, damping: typing.SupportsFloat | typing.SupportsIndex | None = None, max_force: typing.SupportsFloat | typing.SupportsIndex | None = None, base_position: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"] = [0.0, 0.0, 0.0], base_rotation: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(4)"] = [0.0, 0.0, 0.0, 1.0], default_density: typing.SupportsFloat | typing.SupportsIndex = 1000.0, render_visuals: bool = True, drive_limits_are_forces: bool = True) -> tuple[Articulation, list[Mesh], list[str], list[str], Group, list]:
        """
        Import a USD robot as a finalized Articulation in the pose the file authors. Returns (articulation, meshes, joint_names, diagnostics, scene, mimics): the meshes are bound to the sim (add them to a scene to render), joint_names lists the actuated joints in drive-target order, diagnostics says what the file holds that could not be imported, scene holds what is outside the robot's bodies, and mimics lists each PhysxMimicJointAPI coupling built as a dict (joint, reference_joint, link and reference_link as indices into meshes, gearing, offset, natural_frequency, damping_ratio), holding q + gearing * q_ref + offset = 0 in radians and metres. articulation.link(name) takes a body's prim path or leaf name. An argument left None takes the file's value: fixed base from a fixed joint to the world, drive gains and effort limits, solver iterations and self-collision from a 'PhysX' variant, which is selected. stiffness, damping and max_force override every drive, in N·m/rad or N/m (USD authors angular gains per degree). base_rotation is x, y, z, w. Needs a build with THREEPP_WITH_USD (HAS_USD).
        """
    def on_post_substep(self, callback: collections.abc.Callable[[typing.SupportsFloat | typing.SupportsIndex], None]) -> int:
        """
        Register callback(dt) fired after each fixed substep. Returns a handle for remove_substep_callback().
        """
    def on_pre_substep(self, callback: collections.abc.Callable[[typing.SupportsFloat | typing.SupportsIndex], None]) -> int:
        """
        Register callback(dt) fired before each fixed substep. Returns a handle for remove_substep_callback().
        """
    def register_sensor(self, sensor: Sensor) -> None:
        """
        Register a sensor (Imu, JointEncoder, ContactSensor, ...) to be sampled from the step loop once per fixed substep, the instant body states are fresh. Call AFTER adding the body the sensor is attached to; raises if the attachment has no managed rigid body. Keep a reference to the sensor: the world does not keep it alive, and a sensor that is collected stops being sampled.
        """
    def remove(self, body: RigidBody) -> None:
        """
        Remove a body (from add / add_static / add_dynamic_convex / add_static_trimesh) from the world and release it — e.g. to rebuild geometry without recreating the world. Any mesh binding is dropped; using the RigidBody handle afterwards raises RuntimeError, and removing it again does nothing.
        """
    def remove_soft_body(self, body: SoftBody) -> None:
        """
        Destroy a soft body: releases the PhysX actor and its GPU/pinned buffers, and (for bodies added from a Mesh) detaches that mesh from its parent. The SoftBody handle is INVALID afterwards.
        """
    def remove_substep_callback(self, handle: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Unregister a pre/post substep callback by its handle. A stale or already-removed handle is a no-op.
        """
    def set_gravity(self, gravity: Vector3) -> None:
        ...
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance the simulation by dt seconds (variable-rate caller, fixed-rate physics). After it returns, every bound mesh's transform reflects the new state. Releases the GIL while stepping.
        """
    def unregister_sensor(self, sensor: Sensor) -> None:
        """
        Stop sampling a previously registered sensor.
        """
    @property
    def environment_id(self) -> int | None:
        """
        Environment scope (None or an int below 1 << 24): every body and articulation added while it is set gets this PhysX environment ID, and bodies in different environments never collide (filtered in the GPU broadphase). Bodies added with None, e.g. terrain built first, collide with every environment. Needs gpu_dynamics or direct_gpu. GpuSim sets it to each robot's index.
        """
    @environment_id.setter
    def environment_id(self, arg1: typing.SupportsInt | typing.SupportsIndex | None) -> None:
        ...
    @property
    def sim_time(self) -> float:
        """
        Accumulated fixed-substep simulation time (s) — the clock stamped onto sensor samples.
        """
class PlanarReflection:
    background: bool
    def __init__(self, resolution_scale: typing.SupportsFloat | typing.SupportsIndex = 0.5, far_distance: typing.SupportsFloat | typing.SupportsIndex = 400.0, clip_bias: typing.SupportsFloat | typing.SupportsIndex = 0.0, background: bool = False) -> None:
        """
        resolution_scale: the target's size as a share of the frame (0.5 = half).
        far_distance: the mirrored camera's far plane in metres; what stands further off stays in the environment map (0 = the camera's own far plane).
        clip_bias: pushes the oblique near plane off the mirror plane (hides seams).
        background: draw scene.background into the mirror (default False: the env map shows there).
        """
    def apply(self, material: MeshPhysicalMaterial) -> None:
        """
        Set the material's planar_reflection and planar_reflection_matrix. The first time (and when the texture is set back to None) call material.needs_update(): the shader is keyed on the texture, as for any map.
        """
    def hide(self, object: Object3D) -> None:
        """
        Set this object invisible for the mirrored render (the water itself, first of all).
        """
    def render(self, renderer: GLRenderer, scene: Object3D, camera: Camera) -> bool:
        """
        Render the mirror for this camera. False when the camera is behind the plane (nothing rendered). Call before the frame's own render.
        """
    def set_plane(self, point: Vector3, normal: Vector3) -> None:
        """
        The mirror plane: a point on it and its normal, world space. Default y = 0, +y.
        """
    @property
    def clip_bias(self) -> float:
        ...
    @clip_bias.setter
    def clip_bias(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def culled_by_far(self) -> int:
        """
        How many objects the far limit left out of the last render.
        """
    @property
    def far_distance(self) -> float:
        ...
    @far_distance.setter
    def far_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def resolution_scale(self) -> float:
        ...
    @resolution_scale.setter
    def resolution_scale(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def texture(self) -> Texture:
        """
        The mirror (scene-linear RGBA, alpha 0 where nothing was drawn), or None before the first render.
        """
    @property
    def texture_matrix(self) -> Matrix4:
        """
        World position -> the mirror's texture coordinates, as of the last render.
        """
class PlaneGeometry(BufferGeometry):
    def __init__(self, width: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 1.0, width_segments: typing.SupportsInt | typing.SupportsIndex = 1, height_segments: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        ...
    @property
    def height(self) -> float:
        ...
    @property
    def width(self) -> float:
        ...
class Plot(Object3D):
    """
    A line plot made of flat meshes and text, drawn by both renderers: grid, ticks, axis labels, legend and any number of series. Its units are screen pixels from the lower-left corner of its box; PlotOverlay puts plots in the corners of a window. It rebuilds itself when rendered.
    """
    class Series:
        """
        One line of a Plot, from Plot.add_series.
        """
        def __len__(self) -> int:
            ...
        def add(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> None:
            """
            Append a sample. A non-finite y leaves a gap. In a window plot, an x below the last one starts over.
            """
        def clear(self) -> None:
            ...
        @typing.overload
        def set(self, ys: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
            """
            Replace the samples with ys against 0, 1, 2, ...
            """
        @typing.overload
        def set(self, xs: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], ys: typing.Annotated[numpy.typing.ArrayLike, numpy.float64]) -> None:
            """
            Replace the samples with ys against xs.
            """
        @property
        def name(self) -> str:
            ...
    def __init__(self, title: str = '', x_label: str = '', y_label: str = '', window: typing.SupportsFloat | typing.SupportsIndex = 0.0, legend_values: bool = False, width: typing.SupportsFloat | typing.SupportsIndex = 420.0, height: typing.SupportsFloat | typing.SupportsIndex = 240.0, theme: str = 'dark', text_height: typing.SupportsFloat | typing.SupportsIndex = 15.0, line_width: typing.SupportsFloat | typing.SupportsIndex = 2.0, scale: typing.SupportsFloat | typing.SupportsIndex = 1.0, x_tick_labels: bool = True) -> None:
        """
        window > 0 shows the last `window` units of x and drops older samples. legend_values puts each series' newest y beside its name. theme: 'dark' or 'light'.
        """
    def add_series(self, name: str = '', color: Color | None = None) -> Plot.Series:
        """
        A new line. Without a color it takes the theme's next one.
        """
    def auto_x_limits(self) -> None:
        ...
    def auto_y_limits(self) -> None:
        ...
    def set_size(self, width: typing.SupportsFloat | typing.SupportsIndex, height: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        The size of the box, before scale.
        """
    def set_x_limits(self, min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_y_limits(self, min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def update(self) -> None:
        """
        Rebuild the drawing now. Rendering does this.
        """
    def x_limits(self) -> tuple[float, float]:
        """
        The x range of the drawing as last built.
        """
    def y_limits(self) -> tuple[float, float]:
        """
        The y range of the drawing as last built.
        """
    @property
    def height(self) -> float:
        ...
    @property
    def series(self) -> list[Plot.Series]:
        ...
    @property
    def width(self) -> float:
        ...
class PlotCorner:
    """
    Members:
    
      TopLeft
    
      TopRight
    
      BottomLeft
    
      BottomRight
    """
    BottomLeft: typing.ClassVar[PlotCorner]  # value = <PlotCorner.BottomLeft: 2>
    BottomRight: typing.ClassVar[PlotCorner]  # value = <PlotCorner.BottomRight: 3>
    TopLeft: typing.ClassVar[PlotCorner]  # value = <PlotCorner.TopLeft: 0>
    TopRight: typing.ClassVar[PlotCorner]  # value = <PlotCorner.TopRight: 1>
    __members__: typing.ClassVar[dict[str, PlotCorner]]  # value = {'TopLeft': <PlotCorner.TopLeft: 0>, 'TopRight': <PlotCorner.TopRight: 1>, 'BottomLeft': <PlotCorner.BottomLeft: 2>, 'BottomRight': <PlotCorner.BottomRight: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class PlotOverlay:
    """
    Plots in the corners of a window, drawn over what is already in the frame:
    
        plots = tp.PlotOverlay()
        angle = plots.add(title='Angle', window=10).add_series('angle')
        # each frame
        renderer.render(scene, camera)
        angle.add(t, value)
        plots.render(renderer)
    """
    def __init__(self, scale: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        """
        scale sizes every plot; None takes the display's content scale.
        """
    def add(self, corner: PlotCorner = PlotCorner.TopRight, title: str = '', x_label: str = '', y_label: str = '', window: typing.SupportsFloat | typing.SupportsIndex = 0.0, legend_values: bool = False, width: typing.SupportsFloat | typing.SupportsIndex = 420.0, height: typing.SupportsFloat | typing.SupportsIndex = 240.0, theme: str = 'dark', text_height: typing.SupportsFloat | typing.SupportsIndex = 15.0, line_width: typing.SupportsFloat | typing.SupportsIndex = 2.0, x_tick_labels: bool = True) -> Plot:
        """
        A new Plot in `corner`; plots that share a corner stack away from it. Arguments as for Plot.
        """
    def remove(self, plot: Plot) -> None:
        ...
    @typing.overload
    def render(self, renderer: GLRenderer) -> None:
        """
        Draw the plots. Call each frame, after the scene has been rendered.
        """
    @typing.overload
    def render(self, renderer: VulkanRenderer) -> None:
        ...
    @property
    def margin(self) -> float:
        ...
    @margin.setter
    def margin(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def scale(self) -> float:
        ...
class PointHit:
    @property
    def barycentric(self) -> Vector3:
        """
        How much of each corner is in `point`; exactly 0 for one that has no part in it.
        """
    @property
    def distance(self) -> float:
        ...
    @property
    def point(self) -> Vector3:
        ...
    @property
    def triangle_index(self) -> int:
        ...
class PointLight(Light):
    def __init__(self, color: Color = ..., intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, distance: typing.SupportsFloat | typing.SupportsIndex = 0.0, decay: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def get_power(self) -> float:
        ...
    def set_power(self, power: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def decay(self) -> float:
        ...
    @decay.setter
    def decay(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def distance(self) -> float:
        ...
    @distance.setter
    def distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def radius(self) -> float:
        """
        Physical source radius (world units). Above 0 the Vulkan renderer traces soft shadows with penumbras that widen with distance; 0 (default) keeps hard shadows. GL ignores it.
        """
    @radius.setter
    def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def shadow(self) -> LightShadow:
        """
        The light's LightShadow (bias, radius, intensity, map_size).
        """
class PointLightHelper(Mesh):
    def __init__(self, light: PointLight, sphere_size: typing.SupportsFloat | typing.SupportsIndex = 1.0, color: Color | None = None) -> None:
        ...
    def update(self) -> None:
        ...
class Points(Object3D):
    cast_shadow: bool
    frustum_culled: bool
    layers: Layers
    matrix_auto_update: bool
    name: str
    position: Vector3
    quaternion: Quaternion
    receive_shadow: bool
    rotation: Euler
    scale: Vector3
    up: Vector3
    visible: bool
    def __init__(self, geometry: BufferGeometry = None, material: typing.Any = None) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def add(self, *args) -> None:
        """
        Add each object as a child. The scene keeps the C++ object, not the Python one: keep a reference of your own to an instance of a class you derived, or children, parent and a raycast give it back as the threepp class, without your attributes and methods.
        """
    def clear(self) -> None:
        ...
    def get_object_by_name(self, name: str) -> Object3D:
        ...
    def get_user_data(self, key: str) -> typing.Any:
        ...
    def get_world_direction(self) -> Vector3:
        ...
    def get_world_position(self) -> Vector3:
        ...
    def get_world_quaternion(self) -> Quaternion:
        ...
    def get_world_scale(self) -> Vector3:
        ...
    def local_to_world(self, vector: Vector3) -> Vector3:
        ...
    @typing.overload
    def look_at(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @typing.overload
    def look_at(self, vector: Vector3) -> None:
        ...
    def remove(self, object: typing.Any) -> None:
        ...
    def remove_from_parent(self) -> None:
        ...
    def rotate_on_axis(self, axis: Vector3, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_x(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_y(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rotate_z(self, angle: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_user_data(self, key: str, value: str) -> None:
        ...
    def translate_x(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_y(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def translate_z(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def traverse(self, callback: collections.abc.Callable[[typing.Any], None]) -> None:
        ...
    def update_matrix(self) -> None:
        ...
    def update_matrix_world(self, force: bool = False) -> None:
        ...
    def world_to_local(self, vector: Vector3) -> Vector3:
        ...
    @property
    def children(self) -> list[Object3D]:
        ...
    @property
    def geometry(self) -> BufferGeometry:
        ...
    @property
    def id(self) -> int:
        ...
    @property
    def material(self) -> Material | None:
        ...
    @property
    def matrix_world(self) -> Matrix4:
        ...
    @property
    def parent(self) -> Object3D:
        ...
    @property
    def ray_cast_shadow(self) -> bool | None:
        """
        Vulkan ray-traced shadow override: True casts (also for geometry under a Camera, which casts no ray shadow by default), False never casts (still seen by reflections), None keeps the default. Read off the mesh, else its nearest ancestor that sets one. None by default.
        """
    @ray_cast_shadow.setter
    def ray_cast_shadow(self, arg1: bool | None) -> None:
        ...
    @property
    def ray_shadow_distance(self) -> float:
        """
        Vulkan ray-traced shadow level of detail: each instance whose bounds lie wholly farther than this many metres from the eye is left out of the shadow and GI rays (sun, soft sun, translucency, fog shafts, GI and probe rays; reflections still see it), so a dense far forest stops costing every shadow ray its triangles. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_distance.setter
    def ray_shadow_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_from(self) -> float:
        """
        The reverse of ray_shadow_distance, for a far shadow proxy such as impostor cards: an instance whose bounds reach nearer than this many metres casts no ray-traced shadow, and one wholly beyond it casts even while its LOD fade (InstancedMesh.set_fades) hides it from the raster. Set it to the detailed mesh's ray_shadow_distance so each tree casts from exactly one of the two. Read off the mesh, else its nearest ancestor that sets one. 0 (off) by default.
        """
    @ray_shadow_from.setter
    def ray_shadow_from(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_shadow_stand_in(self) -> bool:
        """
        For the last level of detail that is a model, where a flat picture (a transparent material, which casts no shadow) is drawn in its place farther off. True: an instance that its LOD fade (Mesh.set_fade, InstancedMesh.set_fades) takes out goes on casting its Vulkan ray-traced shadow, so the light on the ground stays as it was where the levels change hands. The picture is not darkened by the model it stands for, and no reflection shows the model. Fade 0 is out; fade 0 with the complement set has yet to come in and casts nothing. Read off the mesh, else its nearest ancestor that sets one. False by default.
        """
    @ray_shadow_stand_in.setter
    def ray_shadow_stand_in(self, arg1: bool) -> None:
        ...
    @property
    def render_order(self) -> int:
        ...
    @render_order.setter
    def render_order(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def resident(self) -> bool:
        """
        Vulkan renderer hint for a mesh that waits hidden to be shown (a brake light, a muzzle flash): it gets its renderer entries (geometry upload, BLAS, TLAS instance), hidden, from the first render that sees it, so its first show (visible or material.visible True) costs what any later toggle costs instead of a structural scene rebuild. A mesh that has been drawn keeps its entries while hidden anyway; this is for one hidden before it was ever drawn. The price is paid up front, so set it only on meshes that will be shown. Set on a hidden mesh after it was rendered, the next render builds its entries; clearing it keeps the entries a mesh has. False by default; checked on the mesh itself, not inherited; no effect on overlays, particle billboards, ParticleFields or LOD levels.
        """
    @resident.setter
    def resident(self, arg0: bool) -> None:
        ...
    @property
    def uuid(self) -> str:
        ...
class PointsMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    blending: Blending
    color: Color
    color_write: bool
    depth_test: bool
    depth_write: bool
    fog: bool
    force_single_pass: bool
    map: Texture
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    size_attenuation: bool
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., fog: bool = ..., force_single_pass: bool = ..., map: Texture = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., side: Side = ..., size: typing.SupportsFloat | typing.SupportsIndex = ..., size_attenuation: bool = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def size(self) -> float:
        ...
    @size.setter
    def size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class PolarGridHelper(LineSegments):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 10.0, sectors: typing.SupportsInt | typing.SupportsIndex = 16, rings: typing.SupportsInt | typing.SupportsIndex = 8, divisions: typing.SupportsInt | typing.SupportsIndex = 64, color1: Color = ..., color2: Color = ...) -> None:
        ...
class PositionalAudio(Object3D):
    @typing.overload
    def __init__(self, listener: AudioListener, file: os.PathLike | str | bytes) -> None:
        ...
    @typing.overload
    def __init__(self, listener: AudioListener, buffer: AudioBuffer) -> None:
        ...
    def play(self) -> None:
        ...
    def play_one_shot(self, volume: typing.SupportsFloat | typing.SupportsIndex = 1.0, rate: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Play the sound once, from the start, over whatever of it already sounds. It is heard from where this object is now until it has rung out, also when the object moves on. Volume and rate are factors on those of set_volume and set_playback_rate. Sixteen can sound at a time; one more takes the place of the oldest.
        """
    def seek_to_start(self) -> None:
        ...
    def set_distance_model(self, model: AudioDistanceModel) -> None:
        ...
    def set_looping(self, loop: bool) -> None:
        ...
    def set_max_distance(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_min_distance(self, distance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_occlusion(self, occlusion: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        0 = unobstructed, 1 = fully occluded: a low-pass filter and a gain dip on this sound. Call at most once per frame with a smoothed value.
        """
    def set_playback_rate(self, rate: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Playback rate / pitch multiplier (1 = as recorded). Applies from the next audio period, a few ms, playing or not. A rate <= 0 is ignored.
        """
    def set_reverb_send(self, send: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        How much of this sound goes to the listener's reverb bus [0, 1].
        """
    def set_rolloff_factor(self, rolloff: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_volume(self, volume: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def stop(self) -> None:
        ...
    def toggle_play(self) -> None:
        ...
    @property
    def is_playing(self) -> bool:
        ...
class PulseKind:
    """
    Transmitted pulse: CW (triangle range response) or a Hann-weighted chirp.
    
    Members:
    
      CW
    
      Chirp
    """
    CW: typing.ClassVar[PulseKind]  # value = <PulseKind.CW: 0>
    Chirp: typing.ClassVar[PulseKind]  # value = <PulseKind.Chirp: 1>
    __members__: typing.ClassVar[dict[str, PulseKind]]  # value = {'CW': <PulseKind.CW: 0>, 'Chirp': <PulseKind.Chirp: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Quaternion:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: Quaternion) -> bool:
        ...
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, y: typing.SupportsFloat | typing.SupportsIndex = 0.0, z: typing.SupportsFloat | typing.SupportsIndex = 0.0, w: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def invert(self) -> Quaternion:
        ...
    def normalize(self) -> Quaternion:
        ...
    def set(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, w: typing.SupportsFloat | typing.SupportsIndex) -> Quaternion:
        ...
    def set_from_axis_angle(self, axis: Vector3, angle: typing.SupportsFloat | typing.SupportsIndex) -> Quaternion:
        ...
    def set_from_euler(self, euler: Euler) -> Quaternion:
        ...
    def slerp(self, qb: Quaternion, t: typing.SupportsFloat | typing.SupportsIndex) -> Quaternion:
        ...
    @property
    def w(self) -> float:
        ...
    @w.setter
    def w(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def x(self) -> float:
        ...
    @x.setter
    def x(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def y(self) -> float:
        ...
    @y.setter
    def y(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z(self) -> float:
        ...
    @z.setter
    def z(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class QuaternionKeyframeTrack(KeyframeTrack):
    def __init__(self, name: str, times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], interpolation: Interpolation | None = None) -> None:
        ...
class RGBELoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes, flip_y: bool = True) -> Texture:
        """
        Load a Radiance .hdr equirectangular environment as a float Texture.
        """
class RadarMaterial:
    """
    Radar backscatter per unit area: Lambert + Kirchhoff glint + an isotropic term, or the NRL sea.
    """
    sea: bool
    @staticmethod
    def concrete() -> RadarMaterial:
        ...
    @staticmethod
    def fibreglass() -> RadarMaterial:
        ...
    @staticmethod
    def metal() -> RadarMaterial:
        ...
    @staticmethod
    def radar_reflector() -> RadarMaterial:
        ...
    @staticmethod
    def rock() -> RadarMaterial:
        ...
    @staticmethod
    def sea_surface() -> RadarMaterial:
        ...
    @staticmethod
    def vegetation() -> RadarMaterial:
        ...
    def __init__(self) -> None:
        ...
    def sigma0(self, cos_theta: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    @property
    def isotropic_db(self) -> float:
        ...
    @isotropic_db.setter
    def isotropic_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lambert_db(self) -> float:
        ...
    @lambert_db.setter
    def lambert_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def reflection_loss_db(self) -> float:
        ...
    @reflection_loss_db.setter
    def reflection_loss_db(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rms_slope(self) -> float:
        ...
    @rms_slope.setter
    def rms_slope(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class RadarMaterials:
    """
    Radar material per stable instance id.
    """
    default_material: RadarMaterial
    def __init__(self) -> None:
        ...
    def clear(self) -> None:
        ...
    def get(self, instance_id: typing.SupportsInt | typing.SupportsIndex) -> RadarMaterial:
        ...
    def set(self, instance_id: typing.SupportsInt | typing.SupportsIndex, material: RadarMaterial) -> None:
        ...
class RadarPolarImage:
    """
    The last revolution, spoke by spoke (relative bearing).
    """
    @property
    def bins(self) -> int:
        ...
    @property
    def display(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    @property
    def label(self) -> numpy.typing.NDArray[numpy.int32]:
        """
        (spokes, bins) int32: instance id of the strongest contributor, -1 none, -3 rain.
        """
    @property
    def max_range(self) -> float:
        ...
    @property
    def min_range(self) -> float:
        ...
    @property
    def snr_db(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    @property
    def spokes(self) -> int:
        ...
    @property
    def time(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    @property
    def world_bearing_deg(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
class RadarPolarization:
    """
    Members:
    
      HH
    
      VV
    """
    HH: typing.ClassVar[RadarPolarization]  # value = <RadarPolarization.HH: 0>
    VV: typing.ClassVar[RadarPolarization]  # value = <RadarPolarization.VV: 1>
    __members__: typing.ClassVar[dict[str, RadarPolarization]]  # value = {'HH': <RadarPolarization.HH: 0>, 'VV': <RadarPolarization.VV: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class RadarPpiDisplay:
    """
    Draws a RadarPolarImage as a PPI scope (RGBA square, top row first).
    """
    style: RadarPpiStyle
    def __init__(self, size: typing.SupportsInt | typing.SupportsIndex = 512) -> None:
        ...
    def draw(self, image: RadarPolarImage, now: typing.SupportsFloat | typing.SupportsIndex, heading_deg: typing.SupportsFloat | typing.SupportsIndex, sweep_deg: typing.SupportsFloat | typing.SupportsIndex, north_up: bool, range_shown: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rgba(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        (size, size, 4) uint8 copy.
        """
    def upload(self, texture: Texture) -> None:
        """
        Write the scope into a same-sized tp.data_texture (rows flipped) and mark it dirty.
        """
    @property
    def size(self) -> int:
        ...
class RadarPpiStyle:
    show_labels: bool
    def __init__(self) -> None:
        ...
    @property
    def afterglow_seconds(self) -> float:
        ...
    @afterglow_seconds.setter
    def afterglow_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ring_step(self) -> float:
        ...
    @ring_step.setter
    def ring_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def trail_seconds(self) -> float:
        ...
    @trail_seconds.setter
    def trail_seconds(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class RainCell:
    """
    A rain shower: a column of rain from the sea up to `top`, with a Gaussian rain-rate profile across (sigma = radius) peaking at rain_rate mm/h, moving at `velocity` (m/s, x and z used).
    """
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, radius: typing.SupportsFloat | typing.SupportsIndex = 300.0, top: typing.SupportsFloat | typing.SupportsIndex = 1500.0, rain_rate: typing.SupportsFloat | typing.SupportsIndex = 8.0, vx: typing.SupportsFloat | typing.SupportsIndex = 0.0, vz: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def centre_at(self, time: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        """
        The centre at scenario time `time` (s).
        """
    @property
    def centre(self) -> Vector3:
        """
        x, z at time 0; y unused
        """
    @centre.setter
    def centre(self, arg0: Vector3) -> None:
        ...
    @property
    def radius(self) -> float:
        ...
    @radius.setter
    def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rain_rate(self) -> float:
        """
        mm/h at the centre
        """
    @rain_rate.setter
    def rain_rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def top(self) -> float:
        """
        world y
        """
    @top.setter
    def top(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def velocity(self) -> Vector3:
        """
        m/s; x, z used
        """
    @velocity.setter
    def velocity(self, arg0: Vector3) -> None:
        ...
class RangeNoiseModel:
    """
    Range noise for a ranging sensor (LIDAR / depth camera). Per RETURN, not per second: sigma = hypot(stddev, r * stddev_per_metre) metres, plus a fixed `bias`. `seed` makes a scan reproducible — same seed and same beam order gives the same cloud on every run and machine. All-zero = a perfect sensor (clean ranges pass through untouched).
    """
    def __init__(self, stddev: typing.SupportsFloat | typing.SupportsIndex = 0.0, stddev_per_metre: typing.SupportsFloat | typing.SupportsIndex = 0.0, bias: typing.SupportsFloat | typing.SupportsIndex = 0.0, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def bias(self) -> float:
        """
        Fixed offset [m]; positive reads long.
        """
    @bias.setter
    def bias(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stddev(self) -> float:
        """
        Constant sigma [m].
        """
    @stddev.setter
    def stddev(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stddev_per_metre(self) -> float:
        """
        Range-proportional sigma [m/m], added in quadrature.
        """
    @stddev_per_metre.setter
    def stddev_per_metre(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Ray:
    direction: Vector3
    origin: Vector3
    def __init__(self, origin: Vector3 = ..., direction: Vector3 = ...) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def apply_matrix4(self, matrix: Matrix4) -> Ray:
        ...
    def at(self, t: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        """
        The point `t` along the ray from its origin.
        """
    def distance_to_point(self, point: Vector3) -> float:
        ...
    def intersects_box(self, box: Box3) -> bool:
        ...
    def look_at(self, v: Vector3) -> Ray:
        ...
    def set(self, origin: Vector3, direction: Vector3) -> Ray:
        ...
class RayHit:
    def __repr__(self) -> str:
        ...
    @property
    def distance(self) -> float:
        ...
    @property
    def normal(self) -> Vector3:
        """
        Geometric face normal, flipped to face the ray origin.
        """
    @property
    def point(self) -> Vector3:
        ...
    @property
    def triangle_index(self) -> int:
        ...
class Raycaster:
    """
    Ray picking (three.js Raycaster). Intersections are sorted nearest first. World matrices are read as they are: after moving objects or the camera, rendering a frame or calling update_matrix_world() on them brings them up to date.
    """
    def __init__(self, origin: Vector3 = ..., direction: Vector3 = ..., near: typing.SupportsFloat | typing.SupportsIndex = 0.0, far: typing.SupportsFloat | typing.SupportsIndex = ...) -> None:
        """
        A ray from origin along direction (normalized), reporting hits between near and far.
        """
    def intersect_object(self, object: typing.Any, recursive: bool = False) -> list[Intersection]:
        """
        Hits on object (and its descendants when recursive), nearest first; [] for a miss.
        """
    def intersect_objects(self, objects: collections.abc.Sequence, recursive: bool = False) -> list[Intersection]:
        """
        Hits on any of objects (and their descendants when recursive), nearest first.
        """
    def set(self, origin: Vector3, direction: Vector3) -> None:
        """
        Re-aim the ray: origin and a normalized direction.
        """
    @typing.overload
    def set_from_camera(self, coords: Vector2, camera: Camera) -> None:
        """
        Aim the ray from the camera through coords in NDC [-1, 1] (x right, y up). From a window pixel (x, y): nx = 2*x/w - 1, ny = 1 - 2*y/h.
        """
    @typing.overload
    def set_from_camera(self, coords: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], camera: Camera) -> None:
        """
        Same, with coords as an (x, y) pair in NDC.
        """
    @property
    def far(self) -> float:
        """
        Hits farther than this are ignored.
        """
    @far.setter
    def far(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def layers(self) -> Layers:
        """
        Only objects sharing a layer channel with this are tested.
        """
    @layers.setter
    def layers(self, arg0: Layers) -> None:
        ...
    @property
    def line_threshold(self) -> float:
        """
        Hit tolerance for Line objects (world units).
        """
    @line_threshold.setter
    def line_threshold(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def near(self) -> float:
        """
        Hits closer than this are ignored.
        """
    @near.setter
    def near(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def points_threshold(self) -> float:
        """
        Hit tolerance for Points objects (world units).
        """
    @points_threshold.setter
    def points_threshold(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ray(self) -> Ray:
        """
        The ray itself (a live view: edits re-aim the raycaster).
        """
    @ray.setter
    def ray(self, arg0: Ray) -> None:
        ...
class RectAreaLight(Light):
    def __init__(self, color: Color = ..., intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, width: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    @property
    def height(self) -> float:
        ...
    @property
    def width(self) -> float:
        ...
class RenderPass(Pass):
    """
    Draws the scene: the head of nearly every chain.
    """
    clear_depth: bool
    override_material: typing.Any
    def __init__(self, scene: typing.Any, camera: Camera) -> None:
        ...
    @property
    def clear_alpha(self) -> float:
        ...
    @clear_alpha.setter
    def clear_alpha(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def clear_color(self) -> Color | None:
        """
        Color to clear to instead of the renderer's, or None.
        """
    @clear_color.setter
    def clear_color(self, arg0: Color | None) -> None:
        ...
class RigidBody:
    """
    Handle to a PhysX actor created via PhysxWorld. Valid only while its world is alive. Velocity/force/kinematic operations require a dynamic body.
    """
    angular_velocity: Vector3
    linear_velocity: Vector3
    def add_force(self, force: Vector3) -> None:
        """
        Apply a continuous force (N), consumed by the next step().
        """
    def add_force_at_pos(self, force: Vector3, world_pos: Vector3) -> None:
        """
        Apply a continuous force (N) at a world-space point: the force plus the torque it makes about the centre of mass, consumed by the next step().
        """
    def add_impulse(self, impulse: Vector3) -> None:
        """
        Apply an instantaneous impulse (kg·m/s).
        """
    def add_torque(self, torque: Vector3) -> None:
        """
        Apply a continuous torque (N·m, world frame), consumed by the next step().
        """
    def set_angular_damping(self, d: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_angular_velocity(self, v: Vector3) -> None:
        ...
    def set_kinematic(self, kinematic: bool) -> None:
        """
        Toggle kinematic mode: the body is driven by set_kinematic_target and ignores forces/gravity.
        """
    def set_kinematic_target(self, position: Vector3, quaternion: Quaternion = ...) -> None:
        ...
    def set_linear_damping(self, d: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_linear_velocity(self, v: Vector3) -> None:
        ...
    def set_pose(self, position: Vector3, quaternion: Quaternion = ...) -> None:
        ...
    def wake_up(self) -> None:
        ...
    @property
    def is_dynamic(self) -> bool:
        ...
    @property
    def mass(self) -> float:
        ...
    @property
    def position(self) -> Vector3:
        ...
    @property
    def quaternion(self) -> Quaternion:
        ...
class RingGeometry(BufferGeometry):
    def __init__(self, inner_radius: typing.SupportsFloat | typing.SupportsIndex = 0.5, outer_radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, theta_segments: typing.SupportsInt | typing.SupportsIndex = 16, phi_segments: typing.SupportsInt | typing.SupportsIndex = 2, theta_start: typing.SupportsFloat | typing.SupportsIndex = 0.0, theta_length: typing.SupportsFloat | typing.SupportsIndex = 6.2831854820251465) -> None:
        ...
class River(Mesh):
    """
    Running water (objects/River.hpp): a brook, a rapid, a mill pond with its sluice, a fall. The shallow-water equations on a grid of cells over `bed`, solved on the GPU by both renderers (OpenGL through Vulkan compute) and on the CPU where there is no Vulkan. Give it a bed, let water in, settle() it, add it to the scene and call step(dt) every frame before rendering. Its material's flow mode draws ripples and foam that run with the water.
    """
    class Water:
        @property
        def depth(self) -> float:
            """
            m, 0 where it is dry.
            """
        @property
        def foam(self) -> float:
            """
            0..1.
            """
        @property
        def level(self) -> float:
            """
            Height of the surface; of the bed where it is dry; -1e9 past the edges of the site.
            """
        @property
        def velocity(self) -> Vector3:
            """
            m/s.
            """
    @staticmethod
    def stream_material(tint: Color = ..., clarity: typing.SupportsFloat | typing.SupportsIndex = 1.2000000476837158) -> MeshPhysicalMaterial:
        """
        Water that is clear to the bottom, `clarity` m of it before the bed is lost to `tint`.
        """
    def __init__(self, bed: typing.Any, x0: typing.SupportsFloat | typing.SupportsIndex, z0: typing.SupportsFloat | typing.SupportsIndex, width: typing.SupportsFloat | typing.SupportsIndex, length: typing.SupportsFloat | typing.SupportsIndex, cell_size: typing.SupportsFloat | typing.SupportsIndex = 0.15000000596046448, material: typing.Any = None, obstacles: collections.abc.Sequence[typing.Any] = [], ground: typing.Any = None, level: typing.Any = None, reach: typing.Any = None, freeboard: typing.SupportsFloat | typing.SupportsIndex = 0.5, roughness: typing.Any = None, inflows: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]] = [], outflows: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex] | tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]] = [], gates: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex] | tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]] = []) -> None:
        """
        The site is the rectangle from (x0, z0), width along x and length along z (m). `bed` is the height of what the water runs over, `ground` of the ground as drawn where the bed is higher, `level` where the water starts (None: dry), `reach` where it may go (None: wherever it could run to, `freeboard` m deep on the way), `roughness` Manning's n (None: 0.045). Each is a number, an array of shape (rows along z, columns along x) spread over the site, or a function of numpy arrays x, z. `obstacles` stand in the water and raise the bed. inflows are (x0, z0, x1, z1, m^3/s), outflows (x0, z0, x1, z1[, level]), gates (x0, z0, x1, z1[, opening in m]).
        """
    def at(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> River.Water:
        """
        The water at a point, as last known (drawn from the GPU, two or three frames late).
        """
    def gate(self, index: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    def gate_flow(self, index: typing.SupportsInt | typing.SupportsIndex) -> float:
        """
        m^3/s under a gate.
        """
    def inflow(self, index: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    def landings(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Where water falls to, what throws up spray: rows of position x y z, velocity x y z (m/s), flow (m^2/s, over a metre of its width).
        """
    def reset(self) -> None:
        """
        The water as it was at the start.
        """
    def sample(self, points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> numpy.typing.NDArray[numpy.float32]:
        """
        at() for an array of points (x, z): rows of depth, level, velocity x y z, foam.
        """
    def set_gate(self, index: typing.SupportsInt | typing.SupportsIndex, opening: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        m.
        """
    def set_inflow(self, index: typing.SupportsInt | typing.SupportsIndex, rate: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        m^3/s.
        """
    def settle(self, seconds: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Asks for `seconds` more, in one go, before the river is next drawn.
        """
    def solve(self) -> None:
        """
        Runs what was asked for now, on the CPU. Once it has been drawn from the GPU the water is the GPU's, and this does nothing.
        """
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Asks for dt seconds more (0.1 at most), run when the river is next drawn.
        """
    @property
    def cell_count(self) -> int:
        """
        Cells the water can reach.
        """
    @property
    def foam_amount(self) -> float:
        """
        How readily the water turns white.
        """
    @foam_amount.setter
    def foam_amount(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def foam_life(self) -> float:
        """
        s.
        """
    @foam_life.setter
    def foam_life(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gravity(self) -> float:
        ...
    @gravity.setter
    def gravity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def volume(self) -> float:
        """
        m^3 in the river.
        """
class RoadSign:
    """
    A sign that Corridors put up.
    """
    def __repr__(self) -> str:
        ...
    @property
    def facing(self) -> Vector3:
        """
        The way the face looks, level.
        """
    @property
    def height(self) -> float:
        """
        Metres.
        """
    @property
    def position(self) -> Vector3:
        """
        The middle of its face.
        """
    @property
    def road(self) -> int:
        """
        The road whose traffic it is for.
        """
    @property
    def sign(self) -> Sign:
        ...
    @property
    def speed(self) -> int:
        """
        km/h, of a speed limit.
        """
    @property
    def width(self) -> float:
        """
        Metres.
        """
class RoadTunnel:
    """
    A tunnel that Corridors dug.
    """
    def __repr__(self) -> str:
        ...
    @property
    def inward(self) -> typing.Annotated[list[Vector3], "FixedSize(2)"]:
        """
        The way from each into the hill, level.
        """
    @property
    def length(self) -> float:
        ...
    @property
    def openings(self) -> typing.Annotated[list[Vector3], "FixedSize(2)"]:
        """
        Both, on the road's surface in its middle.
        """
    @property
    def road(self) -> int:
        """
        The road that goes through it.
        """
class Robot(Object3D):
    def __init__(self) -> None:
        ...
    def compute_end_effector_transform(self, values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], deg: bool = False, enforce_limits: bool = True) -> Matrix4:
        ...
    def get_articulated_joint_info(self) -> list[JointInfo]:
        ...
    def get_end_effector_transform(self) -> Matrix4:
        ...
    def get_joint_range(self, index: typing.SupportsInt | typing.SupportsIndex, deg: bool = False) -> JointRange:
        ...
    def get_joint_ranges(self, deg: bool = False) -> list[JointRange]:
        ...
    def get_joint_speed_limit(self, index: typing.SupportsInt | typing.SupportsIndex) -> float | None:
        """
        Speed limit in rad/s or m/s, or None when the joint has none.
        """
    def get_joint_value(self, index: typing.SupportsInt | typing.SupportsIndex, deg: bool = False) -> float:
        ...
    def joint_values(self, deg: bool = False) -> list[float]:
        ...
    def set_end_effector(self, link_name: str) -> None:
        """
        Retarget FK/IK at the named link. Recomputes the root-to-tool path and therefore `chain_dofs`. Raises if the link is unknown.
        """
    def set_joint_speed_limit(self, index: typing.SupportsInt | typing.SupportsIndex, limit: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        """
        Set a speed limit the description leaves out, or replace the one it gives; None removes it. An IkSolver reads it when it is made.
        """
    def set_joint_value(self, index: typing.SupportsInt | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex, deg: bool = False) -> None:
        ...
    def set_joint_values(self, values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], deg: bool = False) -> None:
        ...
    def show_colliders(self, flag: bool) -> None:
        ...
    @property
    def chain_dofs(self) -> list[int]:
        """
        DOF indices on the root-to-end-effector path, ascending — the only ones an IkSolver is allowed to move. A gripper's finger joints keep their slots in the joint vector but are not here, so closing the hand can never be mistaken for extra reach.
        """
    @property
    def end_effector_link(self) -> str:
        """
        Name of the link FK and IK currently drive.
        """
    @property
    def num_dof(self) -> int:
        ...
class Rock:
    """
    The meshes and the material of one generated rock. Its origin is on the ground in the middle of its footprint, and what is below y = 0 is the part in the soil.
    """
    @property
    def density(self) -> float:
        """
        Of its stone (kg/m3).
        """
    @property
    def levels(self) -> list[BufferGeometry]:
        """
        Geometries from the finest, each cut half as finely as the one before, and thinned where the stone is smooth.
        """
    @property
    def material(self) -> typing.Any:
        ...
    @property
    def max(self) -> Vector3:
        """
        Corner of the bounds.
        """
    @property
    def min(self) -> Vector3:
        """
        Corner of the bounds.
        """
class RockLook:
    """
    What has happened to a rock since it broke loose; see RockParams.dress.
    
    Members:
    
      Broken : Sharp edges, clean stone.
    
      Weathered : A worn, grey-brown skin with rust and runs of water.
    
      Textured : Eaten coarse: pits, crests and beds that stand proud.
    
      Lichened : Crusted over.
    
      Mossy : Under a cover of moss.
    """
    Broken: typing.ClassVar[RockLook]  # value = <RockLook.Broken: 0>
    Lichened: typing.ClassVar[RockLook]  # value = <RockLook.Lichened: 3>
    Mossy: typing.ClassVar[RockLook]  # value = <RockLook.Mossy: 4>
    Textured: typing.ClassVar[RockLook]  # value = <RockLook.Textured: 2>
    Weathered: typing.ClassVar[RockLook]  # value = <RockLook.Weathered: 1>
    __members__: typing.ClassVar[dict[str, RockLook]]  # value = {'Broken': <RockLook.Broken: 0>, 'Weathered': <RockLook.Weathered: 1>, 'Textured': <RockLook.Textured: 2>, 'Lichened': <RockLook.Lichened: 3>, 'Mossy': <RockLook.Mossy: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class RockParams:
    shape: RockShape
    stone: Stone
    def __init__(self) -> None:
        ...
    def dress(self, look: RockLook) -> RockParams:
        """
        Set wear, weathering, coarseness, moss and lichen for a look. Returns self.
        """
    @property
    def coarseness(self) -> float:
        """
        0 smooth, 1 pitted and ridged all over.
        """
    @coarseness.setter
    def coarseness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lichen(self) -> float:
        """
        0 none, 1 crusted over.
        """
    @lichen.setter
    def lichen(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def moss(self) -> float:
        """
        0 none, 1 all but the steepest sides.
        """
    @moss.setter
    def moss(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def size(self) -> float:
        """
        Its longest side on the ground (m).
        """
    @size.setter
    def size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def texture_size(self) -> int:
        """
        Texels a side.
        """
    @texture_size.setter
    def texture_size(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def wear(self) -> float:
        """
        0 sharp, 1 worn round.
        """
    @wear.setter
    def wear(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def weathering(self) -> float:
        """
        Of its colour: 0 the clean stone, 1 an old skin.
        """
    @weathering.setter
    def weathering(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class RockShape:
    """
    Members:
    
      Boulder : Carried and rounded by ice.
    
      Block : Broken along its joints, as under a cliff.
    
      Slab : Split along its bedding: wide and flat.
    
      Cobble : Worn smooth by water.
    
      Outcrop : Bedrock coming out of the ground.
    """
    Block: typing.ClassVar[RockShape]  # value = <RockShape.Block: 1>
    Boulder: typing.ClassVar[RockShape]  # value = <RockShape.Boulder: 0>
    Cobble: typing.ClassVar[RockShape]  # value = <RockShape.Cobble: 3>
    Outcrop: typing.ClassVar[RockShape]  # value = <RockShape.Outcrop: 4>
    Slab: typing.ClassVar[RockShape]  # value = <RockShape.Slab: 2>
    __members__: typing.ClassVar[dict[str, RockShape]]  # value = {'Boulder': <RockShape.Boulder: 0>, 'Block': <RockShape.Block: 1>, 'Slab': <RockShape.Slab: 2>, 'Cobble': <RockShape.Cobble: 3>, 'Outcrop': <RockShape.Outcrop: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class RoomEnvironment(Scene):
    """
    A neutral studio (a white room with a few boxes and six light panels) that is not looked at but turned into an environment map, for image-based light without an HDR file:
    
        pmrem = tp.PMREMGenerator(renderer)
        scene.environment = pmrem.from_scene(tp.RoomEnvironment(), 0.04)
    """
    def __init__(self) -> None:
        ...
    def dispose(self) -> None:
        """
        Free the geometry and materials the room owns.
        """
class RotationOrder:
    """
    Members:
    
      XYZ
    
      YZX
    
      ZXY
    
      XZY
    
      YXZ
    
      ZYX
    """
    XYZ: typing.ClassVar[RotationOrder]  # value = <RotationOrder.XYZ: 0>
    XZY: typing.ClassVar[RotationOrder]  # value = <RotationOrder.XZY: 3>
    YXZ: typing.ClassVar[RotationOrder]  # value = <RotationOrder.YXZ: 4>
    YZX: typing.ClassVar[RotationOrder]  # value = <RotationOrder.YZX: 1>
    ZXY: typing.ClassVar[RotationOrder]  # value = <RotationOrder.ZXY: 2>
    ZYX: typing.ClassVar[RotationOrder]  # value = <RotationOrder.ZYX: 5>
    __members__: typing.ClassVar[dict[str, RotationOrder]]  # value = {'XYZ': <RotationOrder.XYZ: 0>, 'YZX': <RotationOrder.YZX: 1>, 'ZXY': <RotationOrder.ZXY: 2>, 'XZY': <RotationOrder.XZY: 3>, 'YXZ': <RotationOrder.YXZ: 4>, 'ZYX': <RotationOrder.ZYX: 5>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class STLLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes) -> BufferGeometry:
        ...
class SVGLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes, curve_segments: typing.SupportsInt | typing.SupportsIndex = 12) -> Group:
        """
        Load an .svg file as a Group of flat meshes: fills and strokes in document order (render_order), each named after its element's id. curve_segments: points per curve.
        """
    def parse(self, text: str, curve_segments: typing.SupportsInt | typing.SupportsIndex = 12) -> Group:
        """
        Parse SVG XML into a Group of flat meshes: fills and strokes in document order (render_order), each named after its element's id. curve_segments: points per curve.
        """
class SafetyFence(Group):
    """
    Safety fencing round machines, along a line on the floor y = 0: posts, framed panels between them, doors, and gaps for conveyors.
    """
    def __init__(self, params: SafetyFenceParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for the posts, panels and doors, as far open as they are. PhysxWorld.add_collider_boxes makes a body of them.
        """
    @property
    def openings(self) -> list[SafetyFenceOpening]:
        """
        The openings as built: each moved to where it fits between the corners, without those there is no room for.
        """
    @property
    def params(self) -> SafetyFenceParams:
        """
        A copy, with `openings` for its openings: a fence does not change.
        """
    @property
    def posts(self) -> list[tuple[float, float]]:
        """
        Where they stand, as (x, z) pairs.
        """
class SafetyFenceInfill:
    """
    What is in a SafetyFence's panels.
    
    Members:
    
      Mesh : Welded wire, 30 x 50 mm.
    
      Clear : Polycarbonate.
    
      Sheet : Ribbed sheet steel.
    """
    Clear: typing.ClassVar[SafetyFenceInfill]  # value = <SafetyFenceInfill.Clear: 1>
    Mesh: typing.ClassVar[SafetyFenceInfill]  # value = <SafetyFenceInfill.Mesh: 0>
    Sheet: typing.ClassVar[SafetyFenceInfill]  # value = <SafetyFenceInfill.Sheet: 2>
    __members__: typing.ClassVar[dict[str, SafetyFenceInfill]]  # value = {'Mesh': <SafetyFenceInfill.Mesh: 0>, 'Clear': <SafetyFenceInfill.Clear: 1>, 'Sheet': <SafetyFenceInfill.Sheet: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SafetyFenceOpening:
    """
    A way through one side of a SafetyFence, between two posts of its own.
    """
    __hash__: typing.ClassVar[None] = None
    kind: SafetyFenceOpeningKind
    def __eq__(self, arg0: SafetyFenceOpening) -> bool:
        ...
    def __init__(self, kind: SafetyFenceOpeningKind = SafetyFenceOpeningKind.Door, side: typing.SupportsInt | typing.SupportsIndex = 0, at: typing.SupportsFloat | typing.SupportsIndex = 1.0, width: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 0.0, open: typing.SupportsFloat | typing.SupportsIndex = 0.0, flipped: bool = False) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def at(self) -> float:
        """
        Its middle, from that corner.
        """
    @at.setter
    def at(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def flipped(self) -> bool:
        """
        Hinged on the side of the later corner, or sliding that way.
        """
    @flipped.setter
    def flipped(self, arg0: bool) -> None:
        ...
    @property
    def height(self) -> float:
        """
        Of a gap with a panel over it. 0: as high as the fence.
        """
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def open(self) -> float:
        """
        Of a door: 0 shut, 1 all the way. Hinged ones open towards the front.
        """
    @open.setter
    def open(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def side(self) -> int:
        """
        From corner `side` of the path to the next one.
        """
    @side.setter
    def side(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> float:
        """
        Clear, between the posts.
        """
    @width.setter
    def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SafetyFenceOpeningKind:
    """
    Members:
    
      Door : One leaf, hinged.
    
      DoubleDoor
    
      SlidingDoor
    
      Gap : Nothing, or a panel over it.
    """
    Door: typing.ClassVar[SafetyFenceOpeningKind]  # value = <SafetyFenceOpeningKind.Door: 0>
    DoubleDoor: typing.ClassVar[SafetyFenceOpeningKind]  # value = <SafetyFenceOpeningKind.DoubleDoor: 1>
    Gap: typing.ClassVar[SafetyFenceOpeningKind]  # value = <SafetyFenceOpeningKind.Gap: 3>
    SlidingDoor: typing.ClassVar[SafetyFenceOpeningKind]  # value = <SafetyFenceOpeningKind.SlidingDoor: 2>
    __members__: typing.ClassVar[dict[str, SafetyFenceOpeningKind]]  # value = {'Door': <SafetyFenceOpeningKind.Door: 0>, 'DoubleDoor': <SafetyFenceOpeningKind.DoubleDoor: 1>, 'SlidingDoor': <SafetyFenceOpeningKind.SlidingDoor: 2>, 'Gap': <SafetyFenceOpeningKind.Gap: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SafetyFenceParams:
    """
    Lengths in metres.
    """
    infill: SafetyFenceInfill
    post_color: Color
    @staticmethod
    def cell(length: typing.SupportsFloat | typing.SupportsIndex, width: typing.SupportsFloat | typing.SupportsIndex) -> SafetyFenceParams:
        """
        A closed fence round a cell of this size about the origin, its front outside. Side 0 is the one at +z, from -x, and the others follow counterclockwise as seen from above.
        """
    def __init__(self) -> None:
        ...
    @property
    def closed(self) -> bool:
        """
        The last corner joined to the first.
        """
    @closed.setter
    def closed(self, arg0: bool) -> None:
        ...
    @property
    def height(self) -> float:
        ...
    @height.setter
    def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def openings(self) -> list[SafetyFenceOpening]:
        """
        A copy: assign a list to change it.
        """
    @openings.setter
    def openings(self, arg1: collections.abc.Sequence[SafetyFenceOpening]) -> None:
        ...
    @property
    def panel_color(self) -> Color:
        """
        Of the frames and the mesh.
        """
    @panel_color.setter
    def panel_color(self, arg0: Color) -> None:
        ...
    @property
    def panel_width(self) -> float:
        """
        From post to post at most; a side is divided evenly.
        """
    @panel_width.setter
    def panel_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def path(self) -> list[tuple[float, float]]:
        """
        The corners as (x, z) pairs. The front, where people walk, is to the right of the way along them. A copy: assign a list to change it.
        """
    @path.setter
    def path(self, arg1: collections.abc.Sequence[tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex]]) -> None:
        ...
    @property
    def sheet_color(self) -> Color:
        """
        Of SafetyFenceInfill.Sheet.
        """
    @sheet_color.setter
    def sheet_color(self, arg0: Color) -> None:
        ...
class ScalarField:
    @staticmethod
    def from_numpy(data: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], origin: Vector3, cell_size: typing.SupportsFloat | typing.SupportsIndex) -> ScalarField:
        """
        Field from a (nz, ny, nx) float32 array (the layout data_numpy returns); node (x, y, z) sits at origin + cell_size * (x, y, z).
        """
    def __init__(self) -> None:
        ...
    def at(self, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex, z: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    def data_numpy(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Return field data as (nz, ny, nx) float32 numpy array.
        """
    @property
    def cell_size(self) -> float:
        ...
    @property
    def empty(self) -> bool:
        ...
    @property
    def nx(self) -> int:
        ...
    @property
    def ny(self) -> int:
        ...
    @property
    def nz(self) -> int:
        ...
    @property
    def origin(self) -> Vector3:
        ...
class Scene(Object3D):
    auto_update: bool
    background_rotation: Euler
    environment: Texture
    environment_rotation: Euler
    def __init__(self) -> None:
        ...
    def clear_fog(self) -> None:
        ...
    def set_fog(self, color: Color, near: typing.SupportsFloat | typing.SupportsIndex = 1.0, far: typing.SupportsFloat | typing.SupportsIndex = 1000.0) -> None:
        ...
    def set_fog_exp2(self, color: Color, density: typing.SupportsFloat | typing.SupportsIndex = 0.019999999552965164) -> None:
        """
        Exponential participating-media fog. On Vulkan: Beer-Lambert + volumetric scattering. Call renderer.fog_anisotropy to tune the Henyey-Greenstein phase (0 = isotropic, +0.9 = forward god-rays, -0.9 = back-scatter halo).
        """
    @property
    def background(self) -> Background:
        """
        What is behind the scene: a Color or a hex int, or a Texture (an equirect HDR from RGBELoader, say). Assign None for nothing.
        """
    @background.setter
    def background(self, arg1: typing.Any) -> None:
        ...
    @property
    def background_blurriness(self) -> float:
        """
        Blur of a texture background, 0 (sharp) .. 1 (fully diffuse).
        """
    @background_blurriness.setter
    def background_blurriness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def background_intensity(self) -> float:
        """
        Linear multiplier on a texture background (not a Color one).
        """
    @background_intensity.setter
    def background_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def environment_intensity(self) -> float:
        """
        Multiplier on the image-based light of every material lit by `environment`.
        """
    @environment_intensity.setter
    def environment_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def override_material(self) -> Material | None:
        ...
    @override_material.setter
    def override_material(self, arg1: typing.Any) -> None:
        ...
    @property
    def wind(self) -> SceneWind:
        """
        The scene's SceneWind (InstancedMesh.sway).
        """
    @wind.setter
    def wind(self, arg0: SceneWind) -> None:
        ...
class SceneWind:
    """
    The wind that swaying instanced meshes lean with (InstancedMesh.sway): gusts travelling downwind, a breath and a wandering direction. `time` is the caller's clock in seconds: held, the plants stand still.
    """
    def __init__(self, toward: typing.Any = None, strength: typing.SupportsFloat | typing.SupportsIndex = 0.0, time: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def strength(self) -> float:
        """
        1: lean and flutter as set on each mesh; 0: calm.
        """
    @strength.setter
    def strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def time(self) -> float:
        """
        The wind's clock, s.
        """
    @time.setter
    def time(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def toward(self) -> Vector2:
        """
        The way the air moves, in world x and z.
        """
    @toward.setter
    def toward(self, arg1: typing.Any) -> None:
        ...
class Sensor:
    """
    Abstract base of the sensor suite. Register a concrete sensor with PhysxWorld.register_sensor to have it sampled from the step loop.
    """
    def advance_clock(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Advance the sensor clock by dt seconds.
        """
    @property
    def rate_hz(self) -> float:
        """
        Target sample rate (Hz); 0 = every physics substep.
        """
    @rate_hz.setter
    def rate_hz(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sim_time(self) -> float:
        """
        The sensor's clock (s) — the time base every measurement is stamped with. Latched from the world automatically while registered with a PhysxWorld; drive it yourself (advance_clock / sim_time = t) for a sensor pulled from a render loop. Always sim time, never wall time, so a replayed run reproduces its timestamps.
        """
    @sim_time.setter
    def sim_time(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class ShadowMaterial(Material):
    alpha_hash: bool
    blending: Blending
    color: Color
    color_write: bool
    depth_test: bool
    depth_write: bool
    fog: bool
    force_single_pass: bool
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., fog: bool = ..., force_single_pass: bool = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., side: Side = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class Shape(Path):
    def __init__(self, points: collections.abc.Sequence[Vector2] = []) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def extract_points(self, divisions: typing.SupportsInt | typing.SupportsIndex = 12) -> tuple[list[Vector2], list[list[Vector2]]]:
        """
        (outline, holes) as point lists, sampling every curve segment with `divisions` steps.
        """
    @property
    def holes(self) -> list[Path]:
        ...
    @holes.setter
    def holes(self, arg0: collections.abc.Sequence[Path]) -> None:
        ...
    @property
    def uuid(self) -> str:
        ...
class ShapeGeometry(BufferGeometry):
    def __init__(self, shapes: typing.Any, curve_segments: typing.SupportsInt | typing.SupportsIndex = 12) -> None:
        ...
class Side:
    """
    Members:
    
      Front
    
      Back
    
      Double
    """
    Back: typing.ClassVar[Side]  # value = <Side.Back: 1>
    Double: typing.ClassVar[Side]  # value = <Side.Double: 2>
    Front: typing.ClassVar[Side]  # value = <Side.Front: 0>
    __members__: typing.ClassVar[dict[str, Side]]  # value = {'Front': <Side.Front: 0>, 'Back': <Side.Back: 1>, 'Double': <Side.Double: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Sign:
    """
    The signs along the roads of Corridors, as Norway has them.
    
    Members:
    
      BendRight : A sharp bend.
    
      BendLeft
    
      BendsRight : Several, the first of them to the right.
    
      BendsLeft
    
      GiveWay
    
      Stop
    
      Priority : Those on side roads give way.
    
      SpeedLimit
    
      Roundabout
    
      Crossing : Pedestrians.
    
      ArrowRight : Round a bend to the right.
    
      ArrowLeft
    """
    ArrowLeft: typing.ClassVar[Sign]  # value = <Sign.ArrowLeft: 11>
    ArrowRight: typing.ClassVar[Sign]  # value = <Sign.ArrowRight: 10>
    BendLeft: typing.ClassVar[Sign]  # value = <Sign.BendLeft: 1>
    BendRight: typing.ClassVar[Sign]  # value = <Sign.BendRight: 0>
    BendsLeft: typing.ClassVar[Sign]  # value = <Sign.BendsLeft: 3>
    BendsRight: typing.ClassVar[Sign]  # value = <Sign.BendsRight: 2>
    Crossing: typing.ClassVar[Sign]  # value = <Sign.Crossing: 9>
    GiveWay: typing.ClassVar[Sign]  # value = <Sign.GiveWay: 4>
    Priority: typing.ClassVar[Sign]  # value = <Sign.Priority: 6>
    Roundabout: typing.ClassVar[Sign]  # value = <Sign.Roundabout: 8>
    SpeedLimit: typing.ClassVar[Sign]  # value = <Sign.SpeedLimit: 7>
    Stop: typing.ClassVar[Sign]  # value = <Sign.Stop: 5>
    __members__: typing.ClassVar[dict[str, Sign]]  # value = {'BendRight': <Sign.BendRight: 0>, 'BendLeft': <Sign.BendLeft: 1>, 'BendsRight': <Sign.BendsRight: 2>, 'BendsLeft': <Sign.BendsLeft: 3>, 'GiveWay': <Sign.GiveWay: 4>, 'Stop': <Sign.Stop: 5>, 'Priority': <Sign.Priority: 6>, 'SpeedLimit': <Sign.SpeedLimit: 7>, 'Roundabout': <Sign.Roundabout: 8>, 'Crossing': <Sign.Crossing: 9>, 'ArrowRight': <Sign.ArrowRight: 10>, 'ArrowLeft': <Sign.ArrowLeft: 11>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Skeleton:
    def __init__(self, bones: collections.abc.Sequence[Bone], bone_inverses: collections.abc.Sequence[Matrix4] = []) -> None:
        """
        A skeleton over `bones`. Without `bone_inverses` they are computed from the bones' current world matrices (the bind pose).
        """
    def calculate_inverses(self) -> None:
        """
        Recompute bone_inverses from the bones' current world matrices.
        """
    def get_bone_by_name(self, name: str) -> Bone:
        """
        The first bone named `name`, or None.
        """
    def pose(self) -> None:
        """
        Move every bone back to its bind pose.
        """
    def update(self) -> None:
        """
        Recompute the bone matrices the skinning reads.
        """
    @property
    def bone_inverses(self) -> list[Matrix4]:
        """
        Inverse bind matrices, one per bone (a copy).
        """
    @property
    def bones(self) -> list[Bone]:
        """
        The bones, in skin-joint order (a copy of the list; the Bone objects are shared).
        """
    @property
    def uuid(self) -> str:
        ...
class SkeletonHelper(LineSegments):
    def __init__(self, skeleton: typing.Any) -> None:
        ...
class SkinnedMesh(Mesh):
    def __init__(self, geometry: BufferGeometry, material: typing.Any) -> None:
        """
        A mesh deformed by a Skeleton. The geometry needs skinIndex and skinWeight (4 per vertex); call bind() with a skeleton before rendering.
        """
    def bind(self, skeleton: Skeleton, bind_matrix: Matrix4 | None = None) -> None:
        """
        Bind `skeleton`. Without `bind_matrix` the mesh's current world matrix is used and the skeleton's inverses are recomputed.
        """
    def normalize_skin_weights(self) -> None:
        """
        Scale each vertex's four skin weights to sum to 1.
        """
    def pose(self) -> None:
        """
        Move the skeleton back to its bind pose.
        """
    @property
    def bind_matrix(self) -> Matrix4:
        """
        The mesh's world matrix at bind time (a copy; set it through bind()).
        """
    @property
    def bind_matrix_inverse(self) -> Matrix4:
        """
        Inverse of bind_matrix (a copy).
        """
    @property
    def bind_mode(self) -> SkinnedMeshBindMode:
        """
        ATTACHED (default): the skin follows the mesh's own transform; DETACHED: the bind matrix is held fixed.
        """
    @bind_mode.setter
    def bind_mode(self, arg0: SkinnedMeshBindMode) -> None:
        ...
    @property
    def skeleton(self) -> Skeleton:
        """
        The bound Skeleton, or None before bind().
        """
class SkinnedMeshBindMode:
    """
    Members:
    
      ATTACHED
    
      DETACHED
    """
    ATTACHED: typing.ClassVar[SkinnedMeshBindMode]  # value = <SkinnedMeshBindMode.ATTACHED: 0>
    DETACHED: typing.ClassVar[SkinnedMeshBindMode]  # value = <SkinnedMeshBindMode.DETACHED: 1>
    __members__: typing.ClassVar[dict[str, SkinnedMeshBindMode]]  # value = {'ATTACHED': <SkinnedMeshBindMode.ATTACHED: 0>, 'DETACHED': <SkinnedMeshBindMode.DETACHED: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Sky(Mesh):
    """
    The Preetham daylight model (three.js's Sky). On the GL renderer a dome the scene sits in, shaded per pixel; on the Vulkan renderer the environment itself: the sky the camera sees, the light the scene is lit by (and its sun, where the scene has no DirectionalLight), baked from these properties each frame they change. A scene.environment outranks it.
    """
    def __init__(self) -> None:
        ...
    @property
    def mie_coefficient(self) -> float:
        """
        Mie scattering: the glow around the sun (0.005 = the model's).
        """
    @mie_coefficient.setter
    def mie_coefficient(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def mie_directional_g(self) -> float:
        """
        How tightly that glow hugs the sun, 0..1 (0.8 = the model's).
        """
    @mie_directional_g.setter
    def mie_directional_g(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rayleigh(self) -> float:
        """
        Rayleigh scattering: the blue of the sky (1 = the model's).
        """
    @rayleigh.setter
    def rayleigh(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sun_position(self) -> Vector3:
        """
        Where the sun stands, as a direction from the origin (its length does not matter); copy a DirectionalLight's position here to keep the two in step.
        """
    @sun_position.setter
    def sun_position(self, arg1: Vector3) -> None:
        ...
    @property
    def turbidity(self) -> float:
        """
        Haze: 2 is a clear sky, 10 a hazy one.
        """
    @turbidity.setter
    def turbidity(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SoftBody:
    """
    Handle to a PhysX deformable volume created via world.add_soft_body. Valid only while its world lives (and until remove_soft_body). The simulation runs on two meshes: a CONFORMING collision tet mesh (what tet_mesh/sim_positions report, and what contact is resolved against) and a voxelised simulation mesh the solver integrates; voxel_resolution sizes the latter.
    """
    def attach_to_world(self, indices: typing.Annotated[numpy.typing.ArrayLike, numpy.int64], points: typing.Any = None) -> DeformableAttachment:
        """
        Hold simulation-mesh vertices `indices` to world points `points` (K, 3) -- where those vertices are now when None -- with a PxDeformableAttachment. Returns its handle; update_pose moves the frame the points are given in. Release it before removing the body.
        """
    def enable_gpu_skinning(self) -> None:
        """
        Blend the visual mesh in the vertex shader from a small per-body tet texture instead of CPU-skinning and re-uploading the full-resolution mesh every step. Call once, right after add_soft_body. Also the cheap option when the visual mesh is NOT drawn at all (an external skinner owns the render surface): it reduces the per-step cost to one few-hundred-texel texture write.
        """
    def set_recompute_normals(self, enabled: bool) -> None:
        """
        Recompute the visual geometry's vertex normals each step (default on). Turn it off when something else owns the normals — it is a full pass over the visual mesh.
        """
    def set_sim_mesh_velocities(self, velocities: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
        """
        Overwrite the simulation mesh's vertex velocities, (M, 3); they take effect at the next simulate. A force F on a vertex of mass m over a step dt is an added F dt / m. Wakes the body (a sleeping volume is not simulated).
        """
    def sim_mesh_state(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        The SIMULATION (voxel) mesh's vertices as an (M, 4) float32 array: world-space x, y, z and inverse mass. The indices attach_to_world and set_sim_mesh_velocities take.
        """
    def sim_mesh_velocities(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        The simulation mesh's vertex velocities, (M, 3) float32.
        """
    def sim_positions(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Current collision-mesh vertex positions as an (N, 3) float32 array, world space. One device->host copy per call — read it once per frame, not once per fish per query.
        """
    def tet_mesh(self) -> tuple:
        """
        ((V, 3) float32 rest vertices, (T, 4) int32 tets) of the cooked CONFORMING collision mesh. Rest vertices are in the template mesh's own local space, so they differ from sim_positions() by the spawn transform only — rest-relative metrics (volume ratio, edge stretch) compare directly. Feed the pair to another solver to run PhysX's tetrahedralisation elsewhere.
        """
    @property
    def is_sleeping(self) -> bool:
        """
        True while PhysX has put the body to sleep (still, and nothing awake touching it).
        """
    @property
    def num_tets(self) -> int:
        """
        Collision-mesh tetrahedron count.
        """
    @property
    def num_vertices(self) -> int:
        """
        Collision-mesh vertex count (the length of sim_positions()).
        """
class SoftMesh(Mesh):
    """
    A mesh of soft, elastic flesh: its surface is filled with a cage of tetrahedra (or, hollow, a skin of them) and simulated, on the GPU inside the frame by VulkanRenderer and on the CPU by the others. The geometry is the shape at rest; its float attribute "part" numbers separate bodies. The simulation runs in the mesh's own frame: leave the mesh at identity, say where the body starts with place(), hold it with pin(), and call step(dt) every frame before rendering.
    """
    class Muscle:
        """
        Makes the body bend itself: the curvature u metres along `axis` from `origin` is curvature * cos(phase - wave_number * u), toward `side`. In the geometry's own coordinates.
        """
        axis: Vector3
        origin: Vector3
        side: Vector3
        @property
        def curvature(self) -> float:
            ...
        @curvature.setter
        def curvature(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def phase(self) -> float:
            ...
        @phase.setter
        def phase(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def stiffness(self) -> float:
            """
            Pa, on top of youngs_modulus: a muscle that pulls is hard.
            """
        @stiffness.setter
        def stiffness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wave_number(self) -> float:
            ...
        @wave_number.setter
        def wave_number(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    gravity: Vector3
    def __init__(self, geometry: BufferGeometry, material: typing.Any, cells: typing.SupportsInt | typing.SupportsIndex = 12, hollow: bool = False, youngs_modulus: typing.SupportsFloat | typing.SupportsIndex = 25000.0, poisson_ratio: typing.SupportsFloat | typing.SupportsIndex = 0.4699999988079071, density: typing.SupportsFloat | typing.SupportsIndex = 1000.0, viscosity: typing.SupportsFloat | typing.SupportsIndex = 0.0020000000949949026, damping: typing.SupportsFloat | typing.SupportsIndex = 2.0, drag: typing.SupportsFloat | typing.SupportsIndex = 0.0, iterations: typing.SupportsInt | typing.SupportsIndex = 3, max_substep: typing.SupportsFloat | typing.SupportsIndex = 0.0020833334419876337, part_contact: bool = False, firmness: collections.abc.Callable[[Vector3], float] = None, rolling: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        firmness(point at rest) says how many times stiffer than youngs_modulus the material is there: bone in flesh, which no muscle bends.
        """
    def add_box(self, center: Vector3, half_extents: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex = 0.0, friction: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, frame: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        """
        `radius` rounds its edges.
        """
    def add_capsule(self, a: Vector3, b: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex, friction: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, frame: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        ...
    def add_frame(self, pose: Matrix4 = None) -> int:
        """
        A rigid frame for pins and colliders to be attached to; returns its number.
        """
    def add_plane(self, point: Vector3, normal: Vector3, friction: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, frame: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        """
        Keeps the body on the side of a plane its normal points to. As for every collider: `frame` is what it is attached to (add_frame), in whose coordinates it is given.
        """
    def add_sphere(self, center: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex, friction: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, frame: typing.SupportsInt | typing.SupportsIndex = -1) -> None:
        ...
    def center_of(self, part: typing.SupportsInt | typing.SupportsIndex) -> Vector3:
        """
        A part's centre of mass, as last known.
        """
    def clear_colliders(self) -> None:
        ...
    def nodes(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Where the cage's nodes were last known to be, a numpy array of shape (N, 3); drawn by Vulkan, a few frames late.
        """
    def pin(self, where: collections.abc.Callable[[Vector3], bool], pose: Matrix4 = None) -> int:
        """
        Holds the material where where(point at rest) is true, in a new frame at `pose`; returns the frame.
        """
    def place(self, pose: Matrix4, part: typing.SupportsInt | typing.SupportsIndex = -1, velocity: Vector3 = ...) -> None:
        """
        Puts the body (one part of it, if given) unstrained at `pose`, moving at `velocity` (m/s).
        """
    def release(self, frame: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Lets go of what the frame holds.
        """
    def set_frame(self, frame: typing.SupportsInt | typing.SupportsIndex, pose: Matrix4) -> None:
        """
        Where the frame is at the end of the next step().
        """
    def solve(self) -> None:
        """
        Runs what step() asked for now, on the CPU, and writes the geometry.
        """
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Asks for dt seconds more (0.1 at most), run when the mesh is next drawn. step(0) says that the frames start from where they are.
        """
    @property
    def cells(self) -> int:
        ...
    @property
    def center(self) -> Vector3:
        ...
    @property
    def collider_count(self) -> int:
        ...
    @property
    def damping(self) -> float:
        """
        1/s, of the motion about the body's own rigid motion.
        """
    @damping.setter
    def damping(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def density(self) -> float:
        """
        kg/m^3.
        """
    @density.setter
    def density(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def drag(self) -> float:
        """
        1/s, toward `wind`.
        """
    @drag.setter
    def drag(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def hollow(self) -> bool:
        ...
    @property
    def iterations(self) -> int:
        """
        Elastic sweeps a substep.
        """
    @iterations.setter
    def iterations(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def max_substep(self) -> float:
        """
        step(dt) is cut into substeps no longer than this (s).
        """
    @max_substep.setter
    def max_substep(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def muscles(self) -> list:
        """
        One for each part. Live: soft.muscles[0].curvature = 3.
        """
    @property
    def node_count(self) -> int:
        ...
    @property
    def part_contact(self) -> bool:
        """
        Whether the parts push on one another, and meet the colliders with their skin; a body of one part has to be made with it.
        """
    @part_contact.setter
    def part_contact(self, arg1: bool) -> None:
        ...
    @property
    def part_count(self) -> int:
        ...
    @property
    def poisson_ratio(self) -> float:
        """
        0.5 would be incompressible.
        """
    @poisson_ratio.setter
    def poisson_ratio(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rolling(self) -> float:
        """
        1/s, of its turning while it touches something: what is limp does not rock or roll on.
        """
    @rolling.setter
    def rolling(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tet_count(self) -> int:
        ...
    @property
    def viscosity(self) -> float:
        """
        The material's own relaxation time (s).
        """
    @viscosity.setter
    def viscosity(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wind(self) -> Vector3:
        """
        The air's velocity (m/s), which `drag` pulls the body toward.
        """
    @wind.setter
    def wind(self, arg0: Vector3) -> None:
        ...
    @property
    def youngs_modulus(self) -> float:
        """
        Pa: 2e3 a jelly, 2.5e4 a fish, 1e6 soft rubber.
        """
    @youngs_modulus.setter
    def youngs_modulus(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SogLoader:
    @staticmethod
    def describe(path: os.PathLike | str | bytes) -> dict:
        """
        What the asset holds, WITHOUT decoding a plane — json only, milliseconds against the gigabyte load() of level 0 costs. Returns a dict: lod_levels, sh_degree, counts (splats per level, finest first), levels (per-level dicts with lod/count/chunks) and bound_min/max. Levels are ALTERNATIVES, not a residual pyramid: each covers the whole scene at its own density, so the counts do not add up to a total.
        """
    @staticmethod
    def is_sog(path: os.PathLike | str | bytes) -> bool:
        """
        Is this a SOG / SuperSplat SSOG asset? Answers by CONTENT (the meta.json / lod-meta.json inside), not by name — a SOG asset is usually an extensionless directory. Never raises: a missing or malformed asset is simply False.
        """
    @staticmethod
    def load(path: os.PathLike | str | bytes, level: typing.SupportsInt | typing.SupportsIndex = 0) -> SplatData:
        """
        Read ONE detail level of a SOG asset into a SplatData. 0 is the finest (and the only legal value for a lone chunk, which declares no levels). Seconds and gigabytes at level 0 on a real scan — call describe() first and pick a coarser level if that is not what you want. Raises RuntimeError naming the offending member, file and numbers.
        
        FRAME: the file's own coordinates, untouched. A SOG re-encoded from a COLMAP .ply is +Y DOWN like its .ply, so the caller flips it the same way — cloud.rotation.x = math.pi is what the editor and the gaussian_splats example do.
        """
    def __init__(self) -> None:
        ...
class SonarEchoKind:
    """
    Members:
    
      NoEcho
    
      Direct
    
      Multipath
    
      Volume
    """
    Direct: typing.ClassVar[SonarEchoKind]  # value = <SonarEchoKind.Direct: 1>
    Multipath: typing.ClassVar[SonarEchoKind]  # value = <SonarEchoKind.Multipath: 2>
    NoEcho: typing.ClassVar[SonarEchoKind]  # value = <SonarEchoKind.NoEcho: 0>
    Volume: typing.ClassVar[SonarEchoKind]  # value = <SonarEchoKind.Volume: 3>
    __members__: typing.ClassVar[dict[str, SonarEchoKind]]  # value = {'NoEcho': <SonarEchoKind.NoEcho: 0>, 'Direct': <SonarEchoKind.Direct: 1>, 'Multipath': <SonarEchoKind.Multipath: 2>, 'Volume': <SonarEchoKind.Volume: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SonarFanDisplay:
    """
    Draws a SonarFrame as the operator's fan (RGBA, top row first).
    """
    show_labels: bool
    def __init__(self, width: typing.SupportsInt | typing.SupportsIndex = 640, height: typing.SupportsInt | typing.SupportsIndex = 400) -> None:
        ...
    def draw(self, frame: SonarFrame, fov_deg: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def rgba(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        (height, width, 4) uint8 copy.
        """
    def upload(self, texture: Texture) -> None:
        """
        Write the fan into a same-sized tp.data_texture (rows flipped) and mark it dirty.
        """
    @property
    def height(self) -> int:
        ...
    @property
    def ring_step(self) -> float:
        ...
    @ring_step.setter
    def ring_step(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> int:
        ...
class SonarFrame:
    """
    One ping: echo level, display value and ground-truth label per (beam, bin).
    """
    def __init__(self) -> None:
        ...
    def range_of_bin(self, bin: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    @property
    def beams(self) -> int:
        ...
    @property
    def bearings_deg(self) -> numpy.typing.NDArray[numpy.float32]:
        ...
    @property
    def bins(self) -> int:
        ...
    @property
    def display(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (beams, bins) float32 in [0, 1] after TVG, gain and log compression.
        """
    @property
    def label(self) -> numpy.typing.NDArray[numpy.int32]:
        """
        (beams, bins) int32: instance id of the strongest echo, -1 none, -2 volume.
        """
    @property
    def label_kind(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        (beams, bins) uint8 SonarEchoKind of the strongest echo.
        """
    @property
    def level_db(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (beams, bins) float32, dB re 1 uPa.
        """
    @property
    def max_range(self) -> float:
        ...
    @property
    def min_range(self) -> float:
        ...
    @property
    def noise_level_db(self) -> float:
        ...
    @property
    def time(self) -> float:
        ...
class SonarImage:
    """
    One sonar frame: echo strength in [0, 1] per (beam, range bin).
    """
    def __init__(self) -> None:
        ...
    def range_of_bin(self, bin: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    @property
    def beams(self) -> int:
        ...
    @property
    def bins(self) -> int:
        ...
    @property
    def intensity(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Echo strength as a (beams, bins) float32 array, beam 0 = left-most.
        """
    @property
    def max_range(self) -> float:
        ...
    @property
    def time(self) -> float:
        """
        Sim time the rays were fired at.
        """
class SonarModel:
    """
    Fan geometry + echo model of an imaging sonar. Angles in the LIDAR frame (azimuth 0 = local -Z, positive toward +X, elevation up). Presets carry swath / beams / aperture / range from the datasheet; no beam pattern.
    """
    @staticmethod
    def blueview_m900() -> SonarModel:
        """
        Teledyne BlueView M900-130: 130 x 20 deg, 768 beams, 100 m.
        """
    @staticmethod
    def gemini_720is() -> SonarModel:
        """
        Tritech Gemini 720is: 120 x 20 deg, 512 beams, 120 m.
        """
    @staticmethod
    def oculus_m750d() -> SonarModel:
        """
        Blueprint Oculus M750d, 750 kHz: 130 x 20 deg, 512 beams, 120 m.
        """
    @staticmethod
    def wide130() -> SonarModel:
        """
        130 x 20 deg, 256 beams, 20 m (the default).
        """
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def attenuation(self) -> float:
        """
        One-way amplitude attenuation, 1/m, applied over the two-way path.
        """
    @attenuation.setter
    def attenuation(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def beams(self) -> int:
        """
        Azimuth beams across the swath.
        """
    @beams.setter
    def beams(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bin_width(self) -> float:
        ...
    @property
    def horizontal_fov(self) -> float:
        """
        Full swath, degrees.
        """
    @horizontal_fov.setter
    def horizontal_fov(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def incidence_floor(self) -> float:
        """
        strength *= floor + (1 - floor) * |n.d|; 0 = Lambertian.
        """
    @incidence_floor.setter
    def incidence_floor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_range(self) -> float:
        ...
    @max_range.setter
    def max_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def min_range(self) -> float:
        """
        Blind zone: closer surfaces are traced through.
        """
    @min_range.setter
    def min_range(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def range_bins(self) -> int:
        ...
    @range_bins.setter
    def range_bins(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def ray_count(self) -> int:
        ...
    @property
    def vertical_aperture(self) -> float:
        """
        Full vertical aperture, degrees.
        """
    @vertical_aperture.setter
    def vertical_aperture(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def vertical_samples(self) -> int:
        """
        Rays per beam through the aperture.
        """
    @vertical_samples.setter
    def vertical_samples(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class SonarReflectivity:
    """
    Echo strength per target, keyed on the stable instance id (renderer.set_object_instance_id). Unlisted surfaces echo at default_value; volume-scatter returns at volume.
    """
    def __init__(self) -> None:
        ...
    def clear(self) -> None:
        ...
    def get(self, instance_id: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    def set(self, instance_id: typing.SupportsInt | typing.SupportsIndex, reflectivity: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def default_value(self) -> float:
        ...
    @default_value.setter
    def default_value(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def volume(self) -> float:
        ...
    @volume.setter
    def volume(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SonarSensor(Object3D, Sensor):
    """
    Forward-looking imaging sonar, ray-cast through the renderer's acceleration structure: a SonarModel fan traced as one dispatch and folded into a SonarImage (echo strength per beam and range bin, a max per bin so the picture is order-independent). Vulkan only; render() once before the first scan.
    
    The sonar sees what the tracer's TLAS holds. Author acoustic proxies on threepp.SENSOR_ONLY_LAYER (mesh.layers.set) with renderer.set_sensor_only_surfaces(True): a solid membrane for a net the camera renders as twine, a cage for a fish. `reflectivity` gives each stable instance id its echo strength (optical material is ignored). `params` is the tracer's LidarParams (max_returns > 1 lets sound pass a transmissive surface; the medium fields add water-column scatter).
    
    Forward is local -Z; look_at() aims the fan. `noise` perturbs ranges and `speckle` multiplies bins, both from seeded streams; both zero by default.
    """
    def __init__(self, model: SonarModel = ...) -> None:
        ...
    def last_returns(self) -> dict:
        """
        Per-ray hits of the last scan as the scan_lidar dict layout, beam-major.
        """
    def reset_noise(self) -> None:
        ...
    def scan(self, renderer: VulkanRenderer) -> SonarImage:
        """
        One scan from the current pose -> SonarImage. Blocks on the trace; call after render().
        """
    def scan_begin(self, renderer: VulkanRenderer) -> bool:
        """
        Fire this frame's scan; collect it with scan_collect on a later frame.
        """
    def scan_collect(self, renderer: VulkanRenderer) -> typing.Any:
        """
        The fired scan's SonarImage, or None when nothing was fired.
        """
    def scan_ready(self, renderer: VulkanRenderer) -> bool:
        ...
    def set_attenuation(self, per_metre: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_incidence_floor(self, floor: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_range_bins(self, bins: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def last_origin(self) -> Vector3:
        ...
    @property
    def model(self) -> SonarModel:
        ...
    @property
    def noise(self) -> RangeNoiseModel:
        """
        Seeded RangeNoiseModel on each ray's range.
        """
    @noise.setter
    def noise(self, arg0: RangeNoiseModel) -> None:
        ...
    @property
    def params(self) -> LidarParams:
        """
        LidarParams of the trace; mutate in place.
        """
    @params.setter
    def params(self, arg0: LidarParams) -> None:
        ...
    @property
    def ray_count(self) -> int:
        ...
    @property
    def reflectivity(self) -> SonarReflectivity:
        """
        SonarReflectivity; mutate in place.
        """
    @reflectivity.setter
    def reflectivity(self, arg0: SonarReflectivity) -> None:
        ...
    @property
    def scan_pending(self) -> bool:
        ...
    @property
    def speckle(self) -> float:
        """
        Multiplicative speckle amplitude: each bin scales by a seeded uniform in [1-s, 1+s].
        """
    @speckle.setter
    def speckle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SpatialAttachment:
    """
    One attachment point of a SpatialTendon, pinned at an offset in a link's actor frame. rest_length and the limits are LEAF-ONLY — PhysX silently ignores them on an interior attachment, so setting one here raises instead of leaving a mis-built routing looking configured.
    """
    def set_limits(self, low: typing.SupportsFloat | typing.SupportsIndex, high: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_taut_length(self, length: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Configure this leaf as a PULL-ONLY cable of the given taut length: low limit -inf (a cable never pushes), high limit `length`. Force appears only once the tendon is longer than this, and is exactly zero when slack. Pair with stiffness=0 and limit_stiffness=k on the tendon.
        """
    @property
    def coefficient(self) -> float:
        """
        Scale on this segment's contribution to the accumulated tendon length.
        """
    @coefficient.setter
    def coefficient(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def is_leaf(self) -> bool:
        ...
    @property
    def limits(self) -> tuple[float, float]:
        ...
    @property
    def relative_offset(self) -> Vector3:
        """
        The attachment point in its link's ACTOR frame.
        """
    @relative_offset.setter
    def relative_offset(self, arg1: Vector3) -> None:
        ...
    @property
    def rest_length(self) -> float:
        """
        Rest length of the bilateral spring for the sub-tendon ending here (leaf only).
        """
    @rest_length.setter
    def rest_length(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SpatialTendon:
    """
    A geometric tendon: a tree of attachment points whose coefficient-weighted segment lengths sum to the tendon length. MUST be built before Articulation.finalize() — PhysX forbids creating one on a scene-resident articulation.
    
    CAVEAT: a sub-tendon applies force only at its leaf and root links, along the root-to-leaf CHORD; interior attachments set the length but exert no force. So a single multi-attachment tendon does NOT reproduce the transverse pulley reaction a real routed cable applies, and its moment arms distal of the first joint are fabricated. For mechanically real routing use one two-attachment tendon per segment, where the chord IS the segment.
    """
    def __init__(self, articulation: Articulation) -> None:
        ...
    def add_attachment(self, link: ArticulationLink, local_offset: Vector3, parent: typing.Any = None, coefficient: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> SpatialAttachment:
        """
        Attach to `link` at `local_offset` in its ACTOR frame. parent=None makes it the root.
        """
    @property
    def damping(self) -> float:
        """
        Documented as acting on both the spring and the limits, so it is not known to be one-sided. Leave 0 for a cable and damp at the joint instead.
        """
    @damping.setter
    def damping(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def limit_stiffness(self) -> float:
        """
        Axial stiffness of the cable in the pull-only construction.
        """
    @limit_stiffness.setter
    def limit_stiffness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def num_attachments(self) -> int:
        ...
    @property
    def offset(self) -> float:
        """
        The actuator: added to the accumulated length, so raising it makes the tendon act shorter, i.e. pull.
        """
    @offset.setter
    def offset(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stiffness(self) -> float:
        """
        Bilateral spring on the length. Leave 0 for a cable: a nonzero stiffness makes the tendon PUSH when it is shorter than its rest length.
        """
    @stiffness.setter
    def stiffness(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class SphereGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, width_segments: typing.SupportsInt | typing.SupportsIndex = 16, height_segments: typing.SupportsInt | typing.SupportsIndex = 12, phi_start: typing.SupportsFloat | typing.SupportsIndex = 0.0, phi_length: typing.SupportsFloat | typing.SupportsIndex = 6.2831854820251465, theta_start: typing.SupportsFloat | typing.SupportsIndex = 0.0, theta_length: typing.SupportsFloat | typing.SupportsIndex = 3.1415927410125732) -> None:
        ...
    @property
    def radius(self) -> float:
        ...
class SplatCloud(Mesh):
    @staticmethod
    def from_sog_lod(path: os.PathLike | str | bytes) -> SplatCloud:
        """
        Load a multi-level SOG asset for DYNAMIC LOD: every other level (0, 2, 4, ...) resident in one cloud, with the LOD table set on it. Every other because residency is the sum of the levels and it is paid twice (GL textures + the Vulkan pass); adjacent levels differ by only 2x, and keeping level 0 is what the close-up invariant needs.
        
        Then call select_lod(cloud, camera, viewport_h) once per frame: it writes submit_ranges for the level and chunks that frame should draw. Until then the finest level draws. A single-level asset comes back with an EMPTY table — it renders plainly and select_lod is a no-op returning 0.
        """
    def __init__(self, data: SplatData) -> None:
        """
        Create a renderable splat cloud. CONSUMES `data` (it is left empty) to avoid copying gigabyte-scale scans; load the file again if you need a second cloud.
        """
    def set_viewport_size(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Override the framebuffer pixel size used for splat scaling — only needed when rendering into a target whose size differs from the renderer's own.
        """
    def update(self, camera: Camera) -> None:
        """
        Sort splats back-to-front for this camera and refresh per-frame state. Cheap when nothing moved. The GL renderer calls it for every draw, so there is no need to.
        """
    @property
    def cpu_bytes(self) -> int:
        """
        Host memory this cloud holds (bytes): splat data + sort scratch, plus the GL data textures once a GL frame has built them. ~423 B/splat at SH degree 3 after a GL draw.
        """
    @property
    def debug_non_finite(self) -> bool:
        """
        Draw non-finite colour fragments magenta instead of discarding them, so a cloud quietly producing NaNs stops looking identical to a healthy one. Default off.
        """
    @debug_non_finite.setter
    def debug_non_finite(self, arg1: bool) -> None:
        ...
    @property
    def lod_held_level(self) -> int:
        """
        Index into lod_levels of the level select_lod is currently holding (hysteresis state lives on the cloud's own table). 0 without LOD. On the per-node path this is the FINEST level in use this frame, since there is no single level any more.
        """
    @property
    def lod_levels(self) -> list:
        """
        The resident detail levels as dicts (lod, base, count, chunks), finest first — empty unless the cloud came from from_sog_lod on a multi-level asset. `base` is the level's first splat index in this cloud.
        """
    @property
    def lod_node_count(self) -> int:
        """
        Leaves of the asset's SSOG tree resident in this cloud. 0 when the asset carries no tree (or no per-node offsets), which is exactly when select_lod falls back to whole-cloud selection.
        """
    @property
    def lod_node_levels(self) -> list:
        """
        The level index each tree node was submitted at by the last per-node select_lod, -1 for a node the frustum culled. Length lod_node_count; all -1 before the first per-node selection. A histogram of this is the readable form of 'what did LOD actually do this frame'.
        """
    @property
    def point_mix(self) -> float:
        """
        0 (default) renders Gaussians; 1 renders every splat as an opaque disc of point_size pixels at its centre, nearest wins — the point cloud view. Values between dissolve one into the other. Same depth sort and mesh occlusion on both backends.
        """
    @point_mix.setter
    def point_mix(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def point_size(self) -> float:
        """
        Disc diameter in pixels at point_mix 1. Floored at 1; default 2.
        """
    @point_size.setter
    def point_size(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def splat_count(self) -> int:
        """
        Number of splats in the cloud.
        """
    @property
    def submit_ranges(self) -> list[tuple[int, int]]:
        """
        Partial submission: a list of (offset, count) ranges into this cloud's splats to draw this frame, in order; empty (default) draws all. The chunk-LOD/culling mechanism, on both renderers. At most 64 ranges are honoured.
        """
    @submit_ranges.setter
    def submit_ranges(self, arg1: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex]]) -> None:
        ...
class SplatData:
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def count(self) -> int:
        """
        Number of splats held.
        """
class SplatLoader:
    @staticmethod
    def is_point_cloud_ply(path: os.PathLike | str | bytes) -> bool:
        """
        Does this .ply hold a colour-only point cloud (x/y/z, no f_dc_0, no faces)? Header only, never raises.
        """
    @staticmethod
    def is_splat_ply(path: os.PathLike | str | bytes) -> bool:
        """
        Does this .ply hold Gaussian splats rather than a mesh? Reads only the header and never raises — a missing or malformed file is simply False.
        """
    @staticmethod
    def load_ply(path: os.PathLike | str | bytes) -> SplatData:
        """
        Load a 3D-Gaussian-Splatting .ply (the format 3DGS optimisers emit) into a SplatData. Header-driven: files with/without normals, extra per-splat properties or any SH degree all parse. Raises RuntimeError with the offending property in the message on anything unrepresentable.
        """
    @staticmethod
    def load_point_cloud_ply(path: os.PathLike | str | bytes, sigma: typing.SupportsFloat | typing.SupportsIndex = 0.0, sigma_per_spacing: typing.SupportsFloat | typing.SupportsIndex = 1.0, opacity: typing.SupportsFloat | typing.SupportsIndex = 1.0, use_normals: bool = True, normal_thickness: typing.SupportsFloat | typing.SupportsIndex = 0.15000000596046448) -> SplatData:
        """
        Load a colour-only point-cloud .ply (binary or ascii; red/green/blue, nx/ny/nz and intensity honoured) as a SplatData of degree-0 Gaussians, one per point. sigma 0 sizes them from the cloud's median neighbour spacing times sigma_per_spacing; a point with normals becomes a disc facing them. Render with SplatCloud.point_mix = 1 for dots, 0 for a closed surface.
        """
    @staticmethod
    def write_ply(data: SplatData, path: os.PathLike | str | bytes) -> None:
        """
        Write a SplatData as a 3DGS .ply (the INRIA layout load_ply reads: channel-major f_rest, log scales, logit opacity, w-first rotation). Raises RuntimeError if the file cannot be written.
        """
    def __init__(self) -> None:
        ...
class SplatPoseSet:
    """
    Members:
    
      Orbit : Outside the fit sphere looking IN. Right for an object, a facade, an outdoor site seen from outside. The default.
    
      Interior : Inside the scan looking OUT, from the fit centre plus jittered stations. Right for a room, a canyon, anything the camera stands IN. Orbiting such a scan reconstructs the OUTSIDE of its walls and never observes the walkable volume at all.
    """
    Interior: typing.ClassVar[SplatPoseSet]  # value = <SplatPoseSet.Interior: 1>
    Orbit: typing.ClassVar[SplatPoseSet]  # value = <SplatPoseSet.Orbit: 0>
    __members__: typing.ClassVar[dict[str, SplatPoseSet]]  # value = {'Orbit': <SplatPoseSet.Orbit: 0>, 'Interior': <SplatPoseSet.Interior: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class SplineCurve(Curve2):
    @staticmethod
    def from_array(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> SplineCurve:
        """
        The constructor with `points` as an (N, 2) float array instead of a list of Vector2.
        """
    def __init__(self, points: collections.abc.Sequence[Vector2] = []) -> None:
        ...
    def __repr__(self) -> str:
        ...
    @property
    def points(self) -> list[Vector2]:
        """
        A list COPY in both directions: assign the property to change it; appending to, or indexing into, what the getter returned changes nothing.
        """
    @points.setter
    def points(self, arg1: collections.abc.Sequence[Vector2]) -> None:
        ...
class SpotLight(Light):
    def __init__(self, color: Color = ..., intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, distance: typing.SupportsFloat | typing.SupportsIndex = 0.0, angle: typing.SupportsFloat | typing.SupportsIndex = 1.0471975803375244, penumbra: typing.SupportsFloat | typing.SupportsIndex = 0.0, decay: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def get_target(self) -> Object3D:
        ...
    def set_target(self, target: Object3D) -> None:
        ...
    @property
    def angle(self) -> float:
        ...
    @angle.setter
    def angle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def decay(self) -> float:
        ...
    @decay.setter
    def decay(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def distance(self) -> float:
        ...
    @distance.setter
    def distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def penumbra(self) -> float:
        ...
    @penumbra.setter
    def penumbra(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def radius(self) -> float:
        """
        Physical source radius (world units). Above 0 the Vulkan renderer traces soft shadows with penumbras that widen with distance; 0 (default) keeps hard shadows. GL ignores it.
        """
    @radius.setter
    def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def shadow(self) -> LightShadow:
        """
        The light's LightShadow (bias, radius, intensity, map_size).
        """
class SpotLightHelper(Object3D):
    def __init__(self, light: SpotLight, color: Color | None = None) -> None:
        ...
    def update(self) -> None:
        ...
class Sprite(Object3D):
    center: Vector2
    def __init__(self, material: SpriteMaterial = None) -> None:
        ...
    @property
    def material(self) -> Material | None:
        ...
    @property
    def screen_anchor(self) -> Vector2:
        """
        The place in the window that position counts from: (0, 0) the bottom-left corner, (1, 1) the top-right, (0, 1), the default, the top-left.
        """
    @screen_anchor.setter
    def screen_anchor(self, arg0: Vector2) -> None:
        ...
    @property
    def screen_space(self) -> bool:
        """
        Draw over the scene, in pixels: position is the offset from screen_anchor, y up, and scale the size. render_order decides what is on top. A parent's transform is not applied.
        """
    @screen_space.setter
    def screen_space(self, arg0: bool) -> None:
        ...
class SpriteMaterial(Material):
    alpha_hash: bool
    alpha_map: Texture
    blending: Blending
    color: Color
    color_write: bool
    depth_test: bool
    depth_write: bool
    fog: bool
    force_single_pass: bool
    map: Texture
    name: str
    polygon_offset: bool
    premultiplied_alpha: bool
    side: Side
    size_attenuation: bool
    stencil_fail: StencilOp
    stencil_func: StencilFunc
    stencil_write: bool
    stencil_z_fail: StencilOp
    stencil_z_pass: StencilOp
    tone_mapped: bool
    transparent: bool
    vertex_colors: bool
    visible: bool
    def __init__(self, *, alpha_hash: bool = ..., alpha_map: Texture = ..., alpha_test: typing.SupportsFloat | typing.SupportsIndex = ..., blending: Blending = ..., color: Color | int | str = ..., color_write: bool = ..., depth_test: bool = ..., depth_write: bool = ..., fog: bool = ..., force_single_pass: bool = ..., map: Texture = ..., name: str = ..., opacity: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset: bool = ..., polygon_offset_factor: typing.SupportsFloat | typing.SupportsIndex = ..., polygon_offset_units: typing.SupportsFloat | typing.SupportsIndex = ..., premultiplied_alpha: bool = ..., rotation: typing.SupportsFloat | typing.SupportsIndex = ..., side: Side = ..., size: typing.SupportsFloat | typing.SupportsIndex = ..., size_attenuation: bool = ..., stencil_fail: StencilOp = ..., stencil_func: StencilFunc = ..., stencil_func_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_ref: typing.SupportsInt | typing.SupportsIndex = ..., stencil_write: bool = ..., stencil_write_mask: typing.SupportsInt | typing.SupportsIndex = ..., stencil_z_fail: StencilOp = ..., stencil_z_pass: StencilOp = ..., tone_mapped: bool = ..., transparent: bool = ..., vertex_colors: bool = ..., visible: bool = ...) -> None:
        """
        The keyword arguments set the properties of the same name: MeshStandardMaterial(color=0xff8800, roughness=0.4). Those not given keep their defaults; a name that is no property raises TypeError.
        """
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    @property
    def alpha_test(self) -> float:
        ...
    @alpha_test.setter
    def alpha_test(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def opacity(self) -> float:
        ...
    @opacity.setter
    def opacity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_factor(self) -> float:
        ...
    @polygon_offset_factor.setter
    def polygon_offset_factor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def polygon_offset_units(self) -> float:
        ...
    @polygon_offset_units.setter
    def polygon_offset_units(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rotation(self) -> float:
        ...
    @rotation.setter
    def rotation(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def size(self) -> float:
        ...
    @size.setter
    def size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_func_mask(self) -> int:
        ...
    @stencil_func_mask.setter
    def stencil_func_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_ref(self) -> int:
        ...
    @stencil_ref.setter
    def stencil_ref(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stencil_write_mask(self) -> int:
        ...
    @stencil_write_mask.setter
    def stencil_write_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class StencilFunc:
    """
    Members:
    
      Never
    
      Less
    
      Equal
    
      LessEqual
    
      Greater
    
      NotEqual
    
      GreaterEqual
    
      Always
    """
    Always: typing.ClassVar[StencilFunc]  # value = <StencilFunc.Always: 519>
    Equal: typing.ClassVar[StencilFunc]  # value = <StencilFunc.Equal: 514>
    Greater: typing.ClassVar[StencilFunc]  # value = <StencilFunc.Greater: 516>
    GreaterEqual: typing.ClassVar[StencilFunc]  # value = <StencilFunc.GreaterEqual: 518>
    Less: typing.ClassVar[StencilFunc]  # value = <StencilFunc.Less: 513>
    LessEqual: typing.ClassVar[StencilFunc]  # value = <StencilFunc.LessEqual: 515>
    Never: typing.ClassVar[StencilFunc]  # value = <StencilFunc.Never: 512>
    NotEqual: typing.ClassVar[StencilFunc]  # value = <StencilFunc.NotEqual: 517>
    __members__: typing.ClassVar[dict[str, StencilFunc]]  # value = {'Never': <StencilFunc.Never: 512>, 'Less': <StencilFunc.Less: 513>, 'Equal': <StencilFunc.Equal: 514>, 'LessEqual': <StencilFunc.LessEqual: 515>, 'Greater': <StencilFunc.Greater: 516>, 'NotEqual': <StencilFunc.NotEqual: 517>, 'GreaterEqual': <StencilFunc.GreaterEqual: 518>, 'Always': <StencilFunc.Always: 519>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class StencilOp:
    """
    Members:
    
      Zero
    
      Keep
    
      Replace
    
      Increment
    
      Decrement
    
      IncrementWrap
    
      DecrementWrap
    
      Invert
    """
    Decrement: typing.ClassVar[StencilOp]  # value = <StencilOp.Decrement: 7683>
    DecrementWrap: typing.ClassVar[StencilOp]  # value = <StencilOp.DecrementWrap: 34056>
    Increment: typing.ClassVar[StencilOp]  # value = <StencilOp.Increment: 7682>
    IncrementWrap: typing.ClassVar[StencilOp]  # value = <StencilOp.IncrementWrap: 34055>
    Invert: typing.ClassVar[StencilOp]  # value = <StencilOp.Invert: 5386>
    Keep: typing.ClassVar[StencilOp]  # value = <StencilOp.Keep: 7680>
    Replace: typing.ClassVar[StencilOp]  # value = <StencilOp.Replace: 7681>
    Zero: typing.ClassVar[StencilOp]  # value = <StencilOp.Zero: 0>
    __members__: typing.ClassVar[dict[str, StencilOp]]  # value = {'Zero': <StencilOp.Zero: 0>, 'Keep': <StencilOp.Keep: 7680>, 'Replace': <StencilOp.Replace: 7681>, 'Increment': <StencilOp.Increment: 7682>, 'Decrement': <StencilOp.Decrement: 7683>, 'IncrementWrap': <StencilOp.IncrementWrap: 34055>, 'DecrementWrap': <StencilOp.DecrementWrap: 34056>, 'Invert': <StencilOp.Invert: 5386>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Stone:
    """
    Members:
    
      Gneiss
    
      Granite
    
      Basalt
    
      Sandstone
    """
    Basalt: typing.ClassVar[Stone]  # value = <Stone.Basalt: 2>
    Gneiss: typing.ClassVar[Stone]  # value = <Stone.Gneiss: 0>
    Granite: typing.ClassVar[Stone]  # value = <Stone.Granite: 1>
    Sandstone: typing.ClassVar[Stone]  # value = <Stone.Sandstone: 3>
    __members__: typing.ClassVar[dict[str, Stone]]  # value = {'Gneiss': <Stone.Gneiss: 0>, 'Granite': <Stone.Granite: 1>, 'Basalt': <Stone.Basalt: 2>, 'Sandstone': <Stone.Sandstone: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class StreamCrossing:
    """
    Where something goes over a stream of Corridors.
    """
    def __repr__(self) -> str:
        ...
    @property
    def clearance(self) -> float:
        """
        From the water, as it usually runs, up to what is over it.
        """
    @property
    def is_trail(self) -> bool:
        ...
    @property
    def passage(self) -> Passage:
        ...
    @property
    def position(self) -> Vector3:
        """
        On its surface, over the middle of the stream.
        """
    @property
    def span(self) -> float:
        """
        Of a bridge from abutment to abutment, of logs their length, of a culvert the pipe's inner diameter.
        """
    @property
    def stream(self) -> int:
        ...
    @property
    def way(self) -> int:
        """
        The road or the walkway, or the trail.
        """
class SurfaceMesh:
    """
    The triangle surface bake_surface fused out of a splat cloud, in WORLD space (the cloud's transform is already in the vertices). Three consumers: make_sensor_mesh() for the renderer's sensors, PhysxWorld.add_static_trimesh for collision, and to_geometry() for anything else.
    """
    def __repr__(self) -> str:
        ...
    def to_geometry(self) -> BufferGeometry:
        """
        The surface as a BufferGeometry (position + index + computed normals), ready for tp.Mesh(geom, material). The hand route is the same thing spelled out: BufferGeometry().set_attribute('position', s.positions) then .set_index(s.indices.reshape(-1)). A tp.Mesh built either way is what PhysxWorld.add_static_trimesh takes — or skip both and hand it make_sensor_mesh(s), which is already a Mesh over these triangles.
        """
    @property
    def empty(self) -> bool:
        ...
    @property
    def indices(self) -> numpy.typing.NDArray[numpy.uint32]:
        """
        Triangles as an (M, 3) uint32 array of vertex indices. A copy.
        """
    @property
    def positions(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Vertices as an (N, 3) float32 array, world space. A copy.
        """
    @property
    def stats(self) -> dict:
        """
        What the bake did and what it dropped, as a dict. The ones that diagnose an empty or wrong bake: observed_voxels 0 means no voxel ever met weight_floor (too few poses agreed); refused_blocks > 0 means max_block_bytes bit; beyond_centre_samples a large fraction of depth_samples under PoseSet.Orbit means YOUR SCAN MAY BE AN INTERIOR — re-bake with PoseSet.Interior. render_ms/fuse_ms/mesh_ms split the cost.
        """
    @property
    def triangle_count(self) -> int:
        ...
    @property
    def vertex_count(self) -> int:
        ...
class SurfaceSet:
    """
    Meshes and points, gathered up to measure distances to. What is added is copied. Each connected part of a mesh that is closed counts as a solid, with the distance below zero inside; a part that is open is a sheet, and the distance to it is positive on both sides.
    """
    def __init__(self) -> None:
        ...
    def add_geometry(self, geometry: BufferGeometry, transform: Matrix4 = ..., solid: bool = True) -> SurfaceSet:
        """
        The triangles of a geometry, moved by `transform`. solid=False: closed parts are shells too.
        """
    def add_object(self, root: Object3D, solid: bool = True) -> SurfaceSet:
        """
        Every visible mesh at or below `root`, instances included, where it is in the world.
        """
    def add_points(self, points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], radius: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> SurfaceSet:
        """
        (N,3) points, each a ball of the given radius: a lidar scan, a depth image, occupied voxels.
        """
    @typing.overload
    def distance(self, point: Vector3, max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> float:
        """
        The exact distance to the nearest surface, below zero inside a solid; max_distance when there is none that near.
        """
    @typing.overload
    def distance(self, points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], max_distance: typing.SupportsFloat | typing.SupportsIndex = ...) -> numpy.typing.NDArray[numpy.float32]:
        """
        The same for (N,3) points, as N distances.
        """
    @property
    def bounds(self) -> Box3:
        ...
    @property
    def empty(self) -> bool:
        ...
class TendonCable:
    """
    A tendon that behaves like a CABLE: routed over via points, pull-only, with a real tension number and optional routing friction.
    
    Neither PhysX tendon is a routed cable, measured on a two-link finger (python/examples/probes/tendon_probe.py): a spatial tendon's interior attachments set the length but exert no force, so its generalized force matches the gradient taken with the via point FROZEN to 0.07 deg and sits 21.06 deg from a real cable; a fixed tendon has no geometry at all. This applies the true frictionless-pulley force at every via point, so torque = -T dL/dq exactly -- measured at 0.02% of magnitude and 0.001 deg of direction against the analytic gradient.
    
    Runs on the CPU physics path only: PhysX rejects link forces under direct-GPU, so batched GPU RL would need the SDK tendons instead.
    """
    class Mode:
        """
        Members:
        
          TENSION : The command IS the cable tension (N) - an ideal motor with a torque loop closed around it. Cannot go unstable: there is no stiffness to explode.
        
          LENGTH : The command is the SPOOLED length (m); tension follows from how far the route is stretched past it, T = k*(L - L_cmd) + c*Ldot, floored at zero. A real series-elastic drivetrain - cable stretch is a property of actual tendons.
        """
        LENGTH: typing.ClassVar[TendonCable.Mode]  # value = <Mode.LENGTH: 1>
        TENSION: typing.ClassVar[TendonCable.Mode]  # value = <Mode.TENSION: 0>
        __members__: typing.ClassVar[dict[str, TendonCable.Mode]]  # value = {'TENSION': <Mode.TENSION: 0>, 'LENGTH': <Mode.LENGTH: 1>}
        def __eq__(self, other: typing.Any) -> bool:
            ...
        def __getstate__(self) -> int:
            ...
        def __hash__(self) -> int:
            ...
        def __index__(self) -> int:
            ...
        def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __int__(self) -> int:
            ...
        def __ne__(self, other: typing.Any) -> bool:
            ...
        def __repr__(self) -> str:
            ...
        def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
            ...
        def __str__(self) -> str:
            ...
        @property
        def name(self) -> str:
            ...
        @property
        def value(self) -> int:
            ...
    def __init__(self, world: ..., mode: TendonCable.Mode = TendonCable.Mode.TENSION) -> None:
        ...
    def add_via_point(self, link: ArticulationLink, local_offset: Vector3) -> None:
        """
        Add a via point on `link` at `local_offset` in the link's ACTOR frame, in order from the actuator end to the insertion. First and last are the anchor and the insertion; everything between is a pulley.
        """
    def add_wrap(self, link: ArticulationLink, local_centre: Vector3, local_axis: Vector3, radius: typing.SupportsFloat | typing.SupportsIndex, side_hint: Vector3, sheathed: bool = False) -> None:
        """
        Between the previous and next via point, run the cable around a cylinder of `radius` centred at `local_centre` on `link` with its axis along `local_axis` (both in the link ACTOR frame). Put the cylinder on a joint, co-axial with the hinge, and the radius IS the tendon standoff. A via point is welded to its link, so a cable strung across a flexing joint chords over it and the moment REVERSES once the distal point swings behind the axis (measured on this hand: an FDP MCP arm running +9.98 mm extended to -5.03 mm at 89 deg). A real tendon slides along the pulley instead; the wrap models that, and the arm then holds at the radius through the whole range.
        """
    def set_damping(self, c: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_friction(self, mu: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Capstan friction at the pulleys. A cable wrapping through angle theta comes out carrying T*exp(-mu*theta) - which is exactly why tendon hands are hard to control precisely: the tension reaching the fingertip is not the tension the motor applied, and the shortfall depends on posture. 0 (default) is the ideal cable; sheathed tendons are typically 0.1-0.4.
        """
    def set_spool_length(self, length: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        LENGTH mode: the spooled length in metres. Pull the cable by REDUCING it.
        """
    def set_stiffness(self, k: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_tension(self, tension: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        TENSION mode: cable tension in newtons. Negative is clamped to zero rather than rejected - a cable asked to push simply goes slack.
        """
    @property
    def length(self) -> float:
        """
        Total routed length (m), from the live link poses.
        """
    @property
    def num_nodes(self) -> int:
        ...
    @property
    def num_path_points(self) -> int:
        """
        Points in the RESOLVED path, wrap arcs included, so it grows as a joint flexes.
        """
    @property
    def path(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        The resolved cable path in world space as an (N, 3) array, actuator end first, wrap arcs included. Draw it: a cable on the wrong side of a joint, or cutting a corner it should wrap, is obvious on sight and nearly invisible in a column of moment arms.
        """
    @property
    def tension(self) -> float:
        """
        Tension at the ACTUATOR end (N) - the value actually applied last substep, not a reconstruction. PhysX exposes no tendon force readback at all, so with an SDK tendon this could only ever be a prediction.
        """
    @property
    def tip_tension(self) -> float:
        """
        Tension at the INSERTION end (N). Equals tension when friction is 0; the ratio is what the routing swallowed.
        """
class TendonJoint:
    """
    One joint DOF bound into a FixedTendon.
    """
    def set_coefficient(self, coefficient: typing.SupportsFloat | typing.SupportsIndex, recip_coefficient: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Re-scale this DOF's contribution. Whether this takes effect on a scene-resident articulation is undocumented — verify with a measured torque change, not a return code.
        """
class TerrainFalloff:
    """
    Members:
    
      Off
    
      Radial
    
      Cone
    """
    Cone: typing.ClassVar[TerrainFalloff]  # value = <TerrainFalloff.Cone: 2>
    Off: typing.ClassVar[TerrainFalloff]  # value = <TerrainFalloff.Off: 0>
    Radial: typing.ClassVar[TerrainFalloff]  # value = <TerrainFalloff.Radial: 1>
    __members__: typing.ClassVar[dict[str, TerrainFalloff]]  # value = {'Off': <TerrainFalloff.Off: 0>, 'Radial': <TerrainFalloff.Radial: 1>, 'Cone': <TerrainFalloff.Cone: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TerrainGenerator:
    def __init__(self, seed: typing.SupportsInt | typing.SupportsIndex = 1337) -> None:
        ...
    def bake_splat_colors(self, params: TerrainParams) -> numpy.typing.NDArray[numpy.uint8]:
        """
        Bake slope/altitude splat into RGBA8 numpy array of shape (dim, dim, 4).
        """
    def bake_splat_texture(self, params: TerrainParams) -> Texture:
        """
        Bake splat colours into a sRGB DataTexture ready for material.map.
        """
    def bake_surface_maps(self, params: TerrainParams, size: typing.SupportsInt | typing.SupportsIndex = 0, normal: bool = True, water_level: typing.SupportsFloat | typing.SupportsIndex | None = None) -> tuple[typing.Any, typing.Any]:
        """
        (albedo, normal) as RGBA8 arrays of shape (size, size, 4), laid out for make_geometry's UVs: rock beds, scree, turf, forest floor, river gravel and snow, and a tangent-space normal map of the broken ground. size 0 = one texel per vertex; normal is None when not asked for; water_level (metres) lays a beach round water you add there.
        """
    def build_field(self, params: TerrainParams) -> None:
        ...
    def create_geometry(self, params: TerrainParams, with_erosion: bool = False) -> BufferGeometry:
        ...
    def displace_to(self, geometry: BufferGeometry, params: TerrainParams) -> None:
        ...
    def erode(self, params: TerrainParams) -> None:
        ...
    def forest_density(self, params: TerrainParams) -> numpy.typing.NDArray[numpy.float32]:
        """
        Where trees stand, [0,1] per field cell (dim, dim): below the forest line, on slopes soil holds, off exposed crests and avalanche chutes.
        """
    def get_field(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Height field as float32 numpy array of shape (dim, dim), values in [0,1].
        """
    def height_at(self, wx: typing.SupportsFloat | typing.SupportsIndex, wz: typing.SupportsFloat | typing.SupportsIndex, params: TerrainParams) -> float:
        ...
    def make_geometry(self, params: TerrainParams) -> BufferGeometry:
        ...
    def reseed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def dim(self) -> int:
        ...
    @property
    def seed(self) -> int:
        ...
class TerrainParams:
    erosion: ErosionType
    falloff: TerrainFalloff
    noise_type: NoiseType
    def __init__(self) -> None:
        ...
    @property
    def amplitude(self) -> float:
        ...
    @amplitude.setter
    def amplitude(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ao_max(self) -> float:
        ...
    @ao_max.setter
    def ao_max(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ao_strength(self) -> float:
        ...
    @ao_strength.setter
    def ao_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def carve(self) -> float:
        ...
    @carve.setter
    def carve(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cliff_amount(self) -> float:
        ...
    @cliff_amount.setter
    def cliff_amount(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cliff_angle(self) -> float:
        ...
    @cliff_angle.setter
    def cliff_angle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cliff_floor(self) -> float:
        ...
    @cliff_floor.setter
    def cliff_floor(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def dry_color(self) -> list[float]:
        ...
    @dry_color.setter
    def dry_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def erosion_age(self) -> int:
        ...
    @erosion_age.setter
    def erosion_age(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def falloff_start(self) -> float:
        ...
    @falloff_start.setter
    def falloff_start(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def feature_scale(self) -> float:
        ...
    @feature_scale.setter
    def feature_scale(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def forest_color(self) -> list[float]:
        ...
    @forest_color.setter
    def forest_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def forest_cover(self) -> float:
        ...
    @forest_cover.setter
    def forest_cover(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def forest_line(self) -> float:
        ...
    @forest_line.setter
    def forest_line(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def gain(self) -> float:
        ...
    @gain.setter
    def gain(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def grass_color(self) -> list[float]:
        ...
    @grass_color.setter
    def grass_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def gravel_color(self) -> list[float]:
        ...
    @gravel_color.setter
    def gravel_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def height_exponent(self) -> float:
        ...
    @height_exponent.setter
    def height_exponent(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lacunarity(self) -> float:
        ...
    @lacunarity.setter
    def lacunarity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def octaves(self) -> int:
        ...
    @octaves.setter
    def octaves(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def resolution(self) -> int:
        ...
    @resolution.setter
    def resolution(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def ridge_sharpness(self) -> float:
        ...
    @ridge_sharpness.setter
    def ridge_sharpness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def river_strength(self) -> float:
        ...
    @river_strength.setter
    def river_strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rock_band_color(self) -> list[float]:
        ...
    @rock_band_color.setter
    def rock_band_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def rock_color(self) -> list[float]:
        ...
    @rock_color.setter
    def rock_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def scree_color(self) -> list[float]:
        ...
    @scree_color.setter
    def scree_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def scree_slope(self) -> float:
        ...
    @scree_slope.setter
    def scree_slope(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def snow_color(self) -> list[float]:
        ...
    @snow_color.setter
    def snow_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def snow_line(self) -> float:
        ...
    @snow_line.setter
    def snow_line(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def snow_noise_amp(self) -> float:
        ...
    @snow_noise_amp.setter
    def snow_noise_amp(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def snow_slope(self) -> float:
        ...
    @snow_slope.setter
    def snow_slope(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def soil_creep(self) -> float:
        ...
    @soil_creep.setter
    def soil_creep(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stain_color(self) -> list[float]:
        ...
    @stain_color.setter
    def stain_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def strata_thickness(self) -> float:
        ...
    @strata_thickness.setter
    def strata_thickness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def strata_tilt(self) -> float:
        ...
    @strata_tilt.setter
    def strata_tilt(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def talus_angle(self) -> float:
        ...
    @talus_angle.setter
    def talus_angle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def terraces(self) -> int:
        ...
    @terraces.setter
    def terraces(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def turf_line(self) -> float:
        ...
    @turf_line.setter
    def turf_line(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def turf_slope(self) -> float:
        ...
    @turf_slope.setter
    def turf_slope(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def valley_fill(self) -> float:
        ...
    @valley_fill.setter
    def valley_fill(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def warp(self) -> float:
        ...
    @warp.setter
    def warp(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def world_size(self) -> float:
        ...
    @world_size.setter
    def world_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Text2D(Mesh):
    def __init__(self, font: Font, text: str = '', size: typing.SupportsFloat | typing.SupportsIndex = 1.0, curve_segments: typing.SupportsInt | typing.SupportsIndex = 3, material: typing.Any = None) -> None:
        ...
    def set_color(self, color: Color) -> None:
        ...
    def set_text(self, text: str) -> None:
        ...
class Text3D(Mesh):
    def __init__(self, font: Font, text: str = '', size: typing.SupportsFloat | typing.SupportsIndex = 1.0, height: typing.SupportsFloat | typing.SupportsIndex = 0.20000000298023224, bevel: bool = False, material: typing.Any = None) -> None:
        ...
    def set_color(self, color: Color) -> None:
        ...
class TextBox:
    """
    Members:
    
      Ink : The string's own ink: the glyph size depends on the string.
    
      Line : One line of the font, ascender to descender: the same glyph size and baseline for every string.
    """
    Ink: typing.ClassVar[TextBox]  # value = <TextBox.Ink: 0>
    Line: typing.ClassVar[TextBox]  # value = <TextBox.Line: 1>
    __members__: typing.ClassVar[dict[str, TextBox]]  # value = {'Ink': <TextBox.Ink: 0>, 'Line': <TextBox.Line: 1>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TextOverlay(Object3D):
    """
    Text on the screen, in front of the 3D scene it is added to:
    
        text = tp.TextOverlay()
        scene.add(text)
        speed = text.add_text('Speed 0 km/h')
        text.add_text('Paused', tp.TextPlace.Center, size=48, color=0xffff00)
        # whenever it changes
        speed.set_text('Speed 12 km/h')
    
    Both renderers draw it with the scene, at the same place whatever the window's size and in the colours given. Labels that share a place are lines below one another, in the order added; a hidden label takes no room. Its own position, rotation and scale have no effect.
    """
    def __init__(self, font: Font | None = None, scale: typing.SupportsFloat | typing.SupportsIndex | None = None) -> None:
        """
        font: None is the built-in one. scale multiplies the sizes and the margin; None takes the display's content scale. Give 1 where the picture must not depend on the machine, as in a film.
        """
    def add_text(self, text: str, place: TextPlace = TextPlace.TopLeft, size: typing.SupportsFloat | typing.SupportsIndex = 20.0, color: Color = 0xffffff) -> TextSprite:
        """
        A new label, size pixels from one line to the next. Change it with set_text, set_color and visible; take it away with remove(label).
        """
    @property
    def margin(self) -> float:
        """
        Pixels to the window's edges, before scale.
        """
    @margin.setter
    def margin(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pixel_scale(self) -> float:
        """
        What multiplies the sizes in here.
        """
class TextPlace:
    """
    Where in the window a TextOverlay label goes.
    
    Members:
    
      TopLeft
    
      Top
    
      TopRight
    
      Left
    
      Center
    
      Right
    
      BottomLeft
    
      Bottom
    
      BottomRight
    """
    Bottom: typing.ClassVar[TextPlace]  # value = <TextPlace.Bottom: 7>
    BottomLeft: typing.ClassVar[TextPlace]  # value = <TextPlace.BottomLeft: 6>
    BottomRight: typing.ClassVar[TextPlace]  # value = <TextPlace.BottomRight: 8>
    Center: typing.ClassVar[TextPlace]  # value = <TextPlace.Center: 4>
    Left: typing.ClassVar[TextPlace]  # value = <TextPlace.Left: 3>
    Right: typing.ClassVar[TextPlace]  # value = <TextPlace.Right: 5>
    Top: typing.ClassVar[TextPlace]  # value = <TextPlace.Top: 1>
    TopLeft: typing.ClassVar[TextPlace]  # value = <TextPlace.TopLeft: 0>
    TopRight: typing.ClassVar[TextPlace]  # value = <TextPlace.TopRight: 2>
    __members__: typing.ClassVar[dict[str, TextPlace]]  # value = {'TopLeft': <TextPlace.TopLeft: 0>, 'Top': <TextPlace.Top: 1>, 'TopRight': <TextPlace.TopRight: 2>, 'Left': <TextPlace.Left: 3>, 'Center': <TextPlace.Center: 4>, 'Right': <TextPlace.Right: 5>, 'BottomLeft': <TextPlace.BottomLeft: 6>, 'Bottom': <TextPlace.Bottom: 7>, 'BottomRight': <TextPlace.BottomRight: 8>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TextSprite(Sprite):
    def __init__(self, font: Font, world_scale: typing.Any = None, box: TextBox = TextBox.Ink) -> None:
        """
        world_scale is the sprite's height. With box=TextBox.Ink (the default) that is the height of the string's own ink, so capitals come out larger than a string with a descender. With box=TextBox.Line it is the height of one line of the font, the same for every string: the baseline lies -descender / (ascender - descender) of world_scale above the bottom edge (Font.ascender, Font.descender).
        """
    def get_text(self) -> str:
        ...
    def get_text_box(self) -> TextBox:
        ...
    def set_color(self, color: Color) -> None:
        ...
    def set_horizontal_alignment(self, alignment: HorizontalAlignment) -> None:
        ...
    def set_raster_rows(self, rows: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Rows of the glyph atlas per line. Equal to world_scale in a camera with one unit per pixel, the glyphs are sharp; 0 returns to the default.
        """
    def set_text(self, text: str) -> None:
        ...
    def set_text_box(self, box: TextBox) -> None:
        """
        What world_scale is the height of: the string's ink, or a line of the font.
        """
    def set_vertical_alignment(self, alignment: VerticalAlignment) -> None:
        ...
    def set_world_scale(self, scale: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Texture:
    center: Vector2
    color_space: ColorSpace
    generate_mipmaps: bool
    mag_filter: Filter
    mapping: Mapping
    min_filter: Filter
    name: str
    offset: Vector2
    repeat: Vector2
    wrap_s: TextureWrapping
    wrap_t: TextureWrapping
    def __init__(self) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def dispose(self) -> None:
        ...
    def needs_update(self) -> None:
        ...
    def to_numpy(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        A copy of a uint8 texture's pixels as a (height, width, channels) uint8 array, rows in the texture's own order.
        """
    def update_data(self, data: typing.Any) -> None:
        """
        Rewrite a uint8 texture's pixels in place from a (height, width, 3|4) uint8 array of the SAME size, and mark it dirty. For per-frame panels (sensor readouts) without churning texture allocations. Raises ValueError for pixels that are not whole numbers from 0 to 255.
        """
    def update_float(self, data: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> None:
        """
        Rewrite a float texture's pixels in place from a (height, width, 3|4) float32 array of the SAME size, and mark it dirty. For ping-ponging a procedural sky.
        """
    def update_matrix(self) -> None:
        ...
    @property
    def anisotropy(self) -> int:
        ...
    @anisotropy.setter
    def anisotropy(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def channel(self) -> int:
        ...
    @channel.setter
    def channel(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def rotation(self) -> float:
        ...
    @rotation.setter
    def rotation(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class TextureLoader:
    def __init__(self, use_cache: bool = True) -> None:
        ...
    def clear_cache(self) -> None:
        ...
    @typing.overload
    def load(self, path: os.PathLike | str | bytes, flip_y: bool = True) -> Texture:
        ...
    @typing.overload
    def load(self, path: os.PathLike | str | bytes, color_space: ColorSpace, flip_y: bool = True) -> Texture:
        ...
class TextureWrapping:
    """
    Members:
    
      Repeat
    
      ClampToEdge
    
      MirroredRepeat
    """
    ClampToEdge: typing.ClassVar[TextureWrapping]  # value = <TextureWrapping.ClampToEdge: 1001>
    MirroredRepeat: typing.ClassVar[TextureWrapping]  # value = <TextureWrapping.MirroredRepeat: 1002>
    Repeat: typing.ClassVar[TextureWrapping]  # value = <TextureWrapping.Repeat: 1000>
    __members__: typing.ClassVar[dict[str, TextureWrapping]]  # value = {'Repeat': <TextureWrapping.Repeat: 1000>, 'ClampToEdge': <TextureWrapping.ClampToEdge: 1001>, 'MirroredRepeat': <TextureWrapping.MirroredRepeat: 1002>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ToneMapping:
    """
    Members:
    
      NoToneMapping
    
      Linear
    
      Reinhard
    
      Cineon
    
      ACESFilmic
    
      Neutral
    
      AgX
    """
    ACESFilmic: typing.ClassVar[ToneMapping]  # value = <ToneMapping.ACESFilmic: 4>
    AgX: typing.ClassVar[ToneMapping]  # value = <ToneMapping.AgX: 7>
    Cineon: typing.ClassVar[ToneMapping]  # value = <ToneMapping.Cineon: 3>
    Linear: typing.ClassVar[ToneMapping]  # value = <ToneMapping.Linear: 1>
    Neutral: typing.ClassVar[ToneMapping]  # value = <ToneMapping.Neutral: 6>
    NoToneMapping: typing.ClassVar[ToneMapping]  # value = <ToneMapping.NoToneMapping: 0>
    Reinhard: typing.ClassVar[ToneMapping]  # value = <ToneMapping.Reinhard: 2>
    __members__: typing.ClassVar[dict[str, ToneMapping]]  # value = {'NoToneMapping': <ToneMapping.NoToneMapping: 0>, 'Linear': <ToneMapping.Linear: 1>, 'Reinhard': <ToneMapping.Reinhard: 2>, 'Cineon': <ToneMapping.Cineon: 3>, 'ACESFilmic': <ToneMapping.ACESFilmic: 4>, 'Neutral': <ToneMapping.Neutral: 6>, 'AgX': <ToneMapping.AgX: 7>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class TorusGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, tube: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, radial_segments: typing.SupportsInt | typing.SupportsIndex = 20, tubular_segments: typing.SupportsInt | typing.SupportsIndex = 64, arc: typing.SupportsFloat | typing.SupportsIndex = 6.2831854820251465) -> None:
        ...
class TorusKnotGeometry(BufferGeometry):
    def __init__(self, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, tube: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, tubular_segments: typing.SupportsInt | typing.SupportsIndex = 64, radial_segments: typing.SupportsInt | typing.SupportsIndex = 16, p: typing.SupportsInt | typing.SupportsIndex = 2, q: typing.SupportsInt | typing.SupportsIndex = 3) -> None:
        ...
class TransformBatch:
    """
    Sets the position, quaternion and (optionally) scale of a fixed list of objects from numpy arrays in one call. Build it once; call set() every frame.
    """
    def __init__(self, objects: collections.abc.Sequence) -> None:
        """
        The objects, in row order. The batch keeps them alive.
        """
    def __len__(self) -> int:
        ...
    def get(self, out: numpy.typing.NDArray[numpy.float64]) -> None:
        """
        Fill out ((len(batch), 7) float64, C order) with each object's LOCAL [px, py, pz, qx, qy, qz, qw]: the rows set() takes. Releases the GIL while it reads.
        """
    def get_world(self, out: numpy.typing.NDArray[numpy.float64]) -> None:
        """
        Fill out ((len(batch), 7) float64, C order) with each object's WORLD position and rotation, decomposed from its matrix_world as it stands (update the roots' matrix_world first). Releases the GIL while it reads.
        """
    def set(self, pq: typing.Annotated[numpy.typing.ArrayLike, numpy.float64], scale_index: typing.Annotated[numpy.typing.ArrayLike, numpy.int64] | None = None, scales: typing.Annotated[numpy.typing.ArrayLike, numpy.float64] | None = None) -> None:
        """
        pq: (len(batch), 7) float64, row k = [px, py, pz, qx, qy, qz, qw] for objects[k], stored the way obj.position.set(px, py, pz) and obj.quaternion.set(qx, qy, qz, qw) store them (float32, and the quaternion's Euler sync). scale_index (m,) int and scales (m, 3): objects[scale_index[j]].scale.set(*scales[j]), after every pose; rows not listed keep their scale. Releases the GIL while it writes.
        """
class TransformControls(Object3D):
    enabled: bool
    show_x: bool
    show_y: bool
    show_z: bool
    def __init__(self, camera: Camera, canvas: Canvas) -> None:
        ...
    def attach(self, object: typing.Any) -> TransformControls:
        """
        Attach the gizmo to an Object3D. Add the TransformControls itself to the scene.
        """
    def detach(self) -> TransformControls:
        ...
    def get_space(self) -> str:
        ...
    def set_mode(self, mode: str) -> None:
        """
        Mode: 'translate' | 'rotate' | 'scale'
        """
    def set_rotation_snap(self, snap: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    def set_scale_snap(self, snap: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    def set_size(self, size: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_space(self, space: str) -> None:
        """
        Space: 'world' | 'local'
        """
    def set_translation_snap(self, snap: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    @property
    def dragging(self) -> bool:
        """
        True while the user is actively dragging the gizmo.
        """
class TreeGenerator:
    def __init__(self, seed: typing.SupportsInt | typing.SupportsIndex = 1337) -> None:
        ...
    def build_skeleton(self, params: TreeParams) -> None:
        ...
    def create_leaf_geometry(self, params: TreeParams) -> BufferGeometry:
        ...
    def create_trunk_geometry(self, params: TreeParams) -> BufferGeometry:
        ...
    def make_leaf_geometry(self, params: TreeParams, foliage: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> BufferGeometry:
        """
        The foliage. foliage is the share of it that is kept, the kept leaves growing to cover for the rest. A spruce (LeafStyle.Needle) is several hundred thousand triangles at 1. Below 1 it has no needles: its twigs are strips (about a twentieth of the triangles), and at 0.25 or less a sliver each. A forest draws 0.35 close by and 0.125 beyond some 50 m.
        """
    def make_trunk_geometry(self, params: TreeParams, min_radius: typing.SupportsFloat | typing.SupportsIndex = 0.0, roundness: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> BufferGeometry:
        """
        The wood. min_radius leaves out branches thinner than that (m), roundness scales the sides round a limb: a thinner copy of the same tree for a tree drawn many times or far away.
        """
    def reseed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def node_count(self) -> int:
        ...
    @property
    def seed(self) -> int:
        ...
class TreeParams:
    bark_style: BarkStyle
    branching_mode: BranchingMode
    crown_shape: CrownShape
    leaf_shape: LeafShape
    leaf_style: LeafStyle
    def __init__(self) -> None:
        ...
    @property
    def attractor_count(self) -> int:
        ...
    @attractor_count.setter
    def attractor_count(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bare_inner(self) -> float:
        ...
    @bare_inner.setter
    def bare_inner(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bark_bump_amp(self) -> float:
        ...
    @bark_bump_amp.setter
    def bark_bump_amp(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bark_bump_amp2(self) -> float:
        ...
    @bark_bump_amp2.setter
    def bark_bump_amp2(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bark_bump_lobes(self) -> int:
        ...
    @bark_bump_lobes.setter
    def bark_bump_lobes(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bark_bump_lobes2(self) -> int:
        ...
    @bark_bump_lobes2.setter
    def bark_bump_lobes2(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def bark_color(self) -> list[float]:
        ...
    @bark_color.setter
    def bark_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def bark_reach(self) -> float:
        ...
    @bark_reach.setter
    def bark_reach(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def branch_droop(self) -> float:
        ...
    @branch_droop.setter
    def branch_droop(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def branch_length(self) -> float:
        ...
    @branch_length.setter
    def branch_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def branch_tip_upturn(self) -> float:
        ...
    @branch_tip_upturn.setter
    def branch_tip_upturn(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def branches_per_whorl(self) -> int:
        ...
    @branches_per_whorl.setter
    def branches_per_whorl(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def clump_height(self) -> float:
        ...
    @clump_height.setter
    def clump_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def crown_base_spread(self) -> float:
        ...
    @crown_base_spread.setter
    def crown_base_spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def crown_clumps(self) -> int:
        ...
    @crown_clumps.setter
    def crown_clumps(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def crown_height(self) -> float:
        ...
    @crown_height.setter
    def crown_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def crown_profile_exponent(self) -> float:
        ...
    @crown_profile_exponent.setter
    def crown_profile_exponent(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def crown_radius_x(self) -> float:
        ...
    @crown_radius_x.setter
    def crown_radius_x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def crown_radius_z(self) -> float:
        ...
    @crown_radius_z.setter
    def crown_radius_z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def dead_limbs(self) -> int:
        ...
    @dead_limbs.setter
    def dead_limbs(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def foliage_occlusion(self) -> float:
        ...
    @foliage_occlusion.setter
    def foliage_occlusion(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def foot_bark(self) -> list[float]:
        ...
    @foot_bark.setter
    def foot_bark(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def foot_height(self) -> float:
        ...
    @foot_height.setter
    def foot_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def influence_distance(self) -> float:
        ...
    @influence_distance.setter
    def influence_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def kill_distance(self) -> float:
        ...
    @kill_distance.setter
    def kill_distance(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leader_fraction(self) -> float:
        ...
    @leader_fraction.setter
    def leader_fraction(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_atlas_cells(self) -> int:
        ...
    @leaf_atlas_cells.setter
    def leaf_atlas_cells(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_clumping(self) -> float:
        ...
    @leaf_clumping.setter
    def leaf_clumping(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_color(self) -> list[float]:
        ...
    @leaf_color.setter
    def leaf_color(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def leaf_density(self) -> float:
        ...
    @leaf_density.setter
    def leaf_density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_droop(self) -> float:
        ...
    @leaf_droop.setter
    def leaf_droop(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_size(self) -> float:
        ...
    @leaf_size.setter
    def leaf_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_spacing(self) -> float:
        ...
    @leaf_spacing.setter
    def leaf_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaf_spread(self) -> float:
        ...
    @leaf_spread.setter
    def leaf_spread(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def leaves_per_cluster(self) -> int:
        ...
    @leaves_per_cluster.setter
    def leaves_per_cluster(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def limb_pitch(self) -> float:
        ...
    @limb_pitch.setter
    def limb_pitch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def limb_rise(self) -> float:
        ...
    @limb_rise.setter
    def limb_rise(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def limb_sag(self) -> float:
        ...
    @limb_sag.setter
    def limb_sag(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def limb_spacing(self) -> float:
        ...
    @limb_spacing.setter
    def limb_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def max_iterations(self) -> int:
        ...
    @max_iterations.setter
    def max_iterations(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def min_branch_radius(self) -> float:
        ...
    @min_branch_radius.setter
    def min_branch_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def needle_core(self) -> float:
        ...
    @needle_core.setter
    def needle_core(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def needle_density(self) -> float:
        ...
    @needle_density.setter
    def needle_density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def needle_parting(self) -> float:
        ...
    @needle_parting.setter
    def needle_parting(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def needle_width(self) -> float:
        ...
    @needle_width.setter
    def needle_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def needled_length(self) -> float:
        ...
    @needled_length.setter
    def needled_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pendant_density(self) -> float:
        ...
    @pendant_density.setter
    def pendant_density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def pendant_length(self) -> float:
        ...
    @pendant_length.setter
    def pendant_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def radial_segments(self) -> int:
        ...
    @radial_segments.setter
    def radial_segments(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def radius_exponent(self) -> float:
        ...
    @radius_exponent.setter
    def radius_exponent(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def randomness(self) -> float:
        ...
    @randomness.setter
    def randomness(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def root_flare_asym(self) -> float:
        ...
    @root_flare_asym.setter
    def root_flare_asym(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def root_girth(self) -> float:
        ...
    @root_girth.setter
    def root_girth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def root_reach(self) -> float:
        ...
    @root_reach.setter
    def root_reach(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def root_rise(self) -> float:
        ...
    @root_rise.setter
    def root_rise(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def segment_length(self) -> float:
        ...
    @segment_length.setter
    def segment_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def shoot_length(self) -> float:
        ...
    @shoot_length.setter
    def shoot_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def shoot_spacing(self) -> float:
        ...
    @shoot_spacing.setter
    def shoot_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def side_shoot_length(self) -> float:
        ...
    @side_shoot_length.setter
    def side_shoot_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def side_shoots(self) -> float:
        ...
    @side_shoots.setter
    def side_shoots(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def side_twig_density(self) -> float:
        ...
    @side_twig_density.setter
    def side_twig_density(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def spray_width(self) -> float:
        ...
    @spray_width.setter
    def spray_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stem_arch(self) -> float:
        ...
    @stem_arch.setter
    def stem_arch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stem_lean(self) -> float:
        ...
    @stem_lean.setter
    def stem_lean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stems(self) -> int:
        ...
    @stems.setter
    def stems(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def stool_radius(self) -> float:
        ...
    @stool_radius.setter
    def stool_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def suckers(self) -> int:
        ...
    @suckers.setter
    def suckers(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def surface_roots(self) -> int:
        ...
    @surface_roots.setter
    def surface_roots(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def tropism(self) -> float:
        ...
    @tropism.setter
    def tropism(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def trunk_bend(self) -> float:
        ...
    @trunk_bend.setter
    def trunk_bend(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def trunk_height(self) -> float:
        ...
    @trunk_height.setter
    def trunk_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def trunk_lean(self) -> float:
        ...
    @trunk_lean.setter
    def trunk_lean(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def trunk_radius(self) -> float:
        ...
    @trunk_radius.setter
    def trunk_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def trunk_twist(self) -> float:
        ...
    @trunk_twist.setter
    def trunk_twist(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def twig_hang(self) -> float:
        ...
    @twig_hang.setter
    def twig_hang(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def twig_shade(self) -> float:
        ...
    @twig_shade.setter
    def twig_shade(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def twig_spacing(self) -> float:
        ...
    @twig_spacing.setter
    def twig_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def upper_bark(self) -> list[float]:
        ...
    @upper_bark.setter
    def upper_bark(self, arg1: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex]) -> None:
        ...
    @property
    def whorl_jitter(self) -> float:
        ...
    @whorl_jitter.setter
    def whorl_jitter(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def whorl_spacing(self) -> float:
        ...
    @whorl_spacing.setter
    def whorl_spacing(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class TubeGeometry(BufferGeometry):
    def __init__(self, path: Curve3, tubular_segments: typing.SupportsInt | typing.SupportsIndex = 64, radius: typing.SupportsFloat | typing.SupportsIndex = 1.0, radial_segments: typing.SupportsInt | typing.SupportsIndex = 8, closed: bool = False) -> None:
        ...
    def get_path(self) -> Curve3:
        ...
    @property
    def radius(self) -> float:
        ...
class Tunnel(Group):
    """
    A road tunnel blown through rock, with sprayed concrete, kerbs, lamps and cables, each end a pipe of concrete cut off along the slope of the hill. Corridors.add_tunnel() makes one for a road through a hill; by itself it is for ground of your own.
    """
    def __init__(self, middle: collections.abc.Iterable, *, bank: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [], width: typing.SupportsFloat | typing.SupportsIndex = 6.5, headroom: typing.SupportsFloat | typing.SupportsIndex = 4.599999904632568, verge: typing.SupportsFloat | typing.SupportsIndex = 1.0, concrete: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, wet: typing.SupportsFloat | typing.SupportsIndex = 0.4000000059604645, lamp_spacing: typing.SupportsFloat | typing.SupportsIndex = 15.0, lamp_color: Color = ..., lamp_intensity: typing.SupportsFloat | typing.SupportsIndex = 1.0, seed: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        """
        middle is the road's surface from one opening to the other, (x, y, z), bank at each of these the metres it goes up for each metre to the right (none: level), width that of the asphalt. The rest as in Corridors.add_tunnel().
        """
    def create_lights(self) -> Group:
        """
        Lights that shine as the lamps do now, for GLRenderer. VulkanRenderer lights the tunnel from the lamps themselves.
        """
    def set_lamp_intensity(self, intensity: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lamps(self) -> list[Vector3]:
        """
        Middles of the lamps' lower faces.
        """
    @property
    def length(self) -> float:
        ...
class URDFLoader:
    def __init__(self) -> None:
        ...
    def load(self, path: os.PathLike | str | bytes) -> Robot:
        """
        Load a .urdf/.xacro file into a Robot (meshes via ModelLoader).
        
        Raises RuntimeError carrying the parser's own explanation - the same text `last_error` holds, which for a xacro failure includes the file and LINE. Read `diagnostics` afterwards for the warnings too, which a load that SUCCEEDS can also produce.
        """
    def parse(self, base_dir: os.PathLike | str | bytes, xml: str) -> Robot:
        """
        Parse URDF XML from a string; base_dir resolves relative mesh paths.
        
        Raises RuntimeError carrying the parser's own explanation, exactly as `load` does. This is the call a ROS node makes on /robot_description, where the XML came off a topic and there is no file to go and look at.
        """
    def set_args(self, args: collections.abc.Mapping[str, str]) -> None:
        """
        xacro arg overrides (equivalent to name:=value on the xacro CLI).
        """
    @property
    def diagnostics(self) -> list[str]:
        """
        Everything the most recent call had to say: warnings first, then errors, each group in the order it was produced.
        
        Not the same as `last_error`, and the difference is the point: the warnings come from the XACRO expansion - a redefined macro, an undeclared attribute being ignored, a name resolved as an arg rather than a property - and a document that produces them still loads. They only ever went to stderr, where a script cannot see them and a GUI has nowhere to show them.
        
        Cleared at the start of every call, so an empty list after a success means there was genuinely nothing to say.
        """
    @property
    def last_error(self) -> str:
        """
        Why the most recent load/parse/parse_articulation failed: the errors it produced, joined into one message. Empty after a call that succeeded, and never empty after one that did not.
        
        The raise already carries this. It is here for the caller that wants to report rather than propagate - a ROS node logging a bad /robot_description and carrying on, say.
        """
class UnrealBloomPass(Pass):
    def __init__(self, resolution: Vector2 = ..., strength: typing.SupportsFloat | typing.SupportsIndex = 1.0, radius: typing.SupportsFloat | typing.SupportsIndex = 0.0, threshold: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    @property
    def radius(self) -> float:
        """
        0..1; higher spreads the glow further.
        """
    @radius.setter
    def radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def strength(self) -> float:
        ...
    @strength.setter
    def strength(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def threshold(self) -> float:
        """
        Luminance a pixel must exceed to bloom.
        """
    @threshold.setter
    def threshold(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Vector2:
    __hash__: typing.ClassVar[None] = None
    def __add__(self, arg0: Vector2) -> Vector2:
        ...
    def __eq__(self, arg0: Vector2) -> bool:
        ...
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, y: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def __mul__(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        ...
    def __repr__(self) -> str:
        ...
    def __sub__(self, arg0: Vector2) -> Vector2:
        ...
    def add(self, v: Vector2) -> Vector2:
        ...
    def clone(self) -> Vector2:
        ...
    def copy(self, v: Vector2) -> Vector2:
        ...
    def distance_to(self, v: Vector2) -> float:
        ...
    def dot(self, v: Vector2) -> float:
        ...
    def length(self) -> float:
        ...
    def multiply_scalar(self, s: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        ...
    def normalize(self) -> Vector2:
        ...
    def set(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> Vector2:
        ...
    def sub(self, v: Vector2) -> Vector2:
        ...
    @property
    def x(self) -> float:
        ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def y(self) -> float:
        ...
    @y.setter
    def y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Vector3:
    __hash__: typing.ClassVar[None] = None
    def __add__(self, arg0: Vector3) -> Vector3:
        ...
    def __eq__(self, arg0: Vector3) -> bool:
        ...
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, y: typing.SupportsFloat | typing.SupportsIndex = 0.0, z: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def __mul__(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        ...
    def __repr__(self) -> str:
        ...
    def __sub__(self, arg0: Vector3) -> Vector3:
        ...
    def add(self, v: Vector3) -> Vector3:
        ...
    def add_scaled_vector(self, v: Vector3, s: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        ...
    def apply_matrix4(self, m: ...) -> Vector3:
        ...
    def apply_quaternion(self, q: ...) -> Vector3:
        ...
    def clone(self) -> Vector3:
        ...
    def copy(self, v: Vector3) -> Vector3:
        ...
    def cross(self, v: Vector3) -> Vector3:
        ...
    def distance_to(self, v: Vector3) -> float:
        ...
    def dot(self, v: Vector3) -> float:
        ...
    def length(self) -> float:
        ...
    def length_sq(self) -> float:
        ...
    def lerp(self, v: Vector3, alpha: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        ...
    def multiply_scalar(self, s: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        ...
    def negate(self) -> Vector3:
        ...
    def normalize(self) -> Vector3:
        ...
    def project(self, camera: ...) -> Vector3:
        ...
    def set(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex) -> Vector3:
        ...
    def sub(self, v: Vector3) -> Vector3:
        ...
    def unproject(self, camera: ...) -> Vector3:
        ...
    @property
    def x(self) -> float:
        ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def y(self) -> float:
        ...
    @y.setter
    def y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z(self) -> float:
        ...
    @z.setter
    def z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Vector4:
    __hash__: typing.ClassVar[None] = None
    def __eq__(self, arg0: Vector4) -> bool:
        ...
    def __init__(self, x: typing.SupportsFloat | typing.SupportsIndex = 0.0, y: typing.SupportsFloat | typing.SupportsIndex = 0.0, z: typing.SupportsFloat | typing.SupportsIndex = 0.0, w: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def __repr__(self) -> str:
        ...
    def set(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, w: typing.SupportsFloat | typing.SupportsIndex) -> Vector4:
        ...
    @property
    def w(self) -> float:
        ...
    @w.setter
    def w(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def x(self) -> float:
        ...
    @x.setter
    def x(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def y(self) -> float:
        ...
    @y.setter
    def y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def z(self) -> float:
        ...
    @z.setter
    def z(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class VectorKeyframeTrack(KeyframeTrack):
    def __init__(self, name: str, times: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], values: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], interpolation: Interpolation | None = None) -> None:
        ...
class VerticalAlignment:
    """
    Members:
    
      Above
    
      Center
    
      Below
    """
    Above: typing.ClassVar[VerticalAlignment]  # value = <VerticalAlignment.Above: 0>
    Below: typing.ClassVar[VerticalAlignment]  # value = <VerticalAlignment.Below: 2>
    Center: typing.ClassVar[VerticalAlignment]  # value = <VerticalAlignment.Center: 1>
    __members__: typing.ClassVar[dict[str, VerticalAlignment]]  # value = {'Above': <VerticalAlignment.Above: 0>, 'Center': <VerticalAlignment.Center: 1>, 'Below': <VerticalAlignment.Below: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class VesselWash:
    """
    What a vessel leaves ON the water behind her: one patch of an ocean's wake field (ocean.wake_field, on before the first render) and her sources in it. Her propulsors' races, the lane her hulls drag, and, where the field has ripples, the waves her weight makes. The same model as Wash in examples/rigs/usv_rig.py. Clear the ocean's sources once a frame (ocean.clear_wake_sources()), then update() every vessel's wash.
    """
    @staticmethod
    def race(thrust: typing.SupportsFloat | typing.SupportsIndex, advance: typing.SupportsFloat | typing.SupportsIndex, area: typing.SupportsFloat | typing.SupportsIndex, jet: bool = False, rho: typing.SupportsFloat | typing.SupportsIndex = 1025.0) -> float:
        """
        The speed of a propulsor's race through the water (m/s), from momentum theory.
        """
    def __init__(self, ocean: DisplacedMesh, patch: typing.SupportsInt | typing.SupportsIndex, *, length: typing.SupportsFloat | typing.SupportsIndex, half_length: typing.SupportsFloat | typing.SupportsIndex, half_beam: typing.SupportsFloat | typing.SupportsIndex, mass: typing.SupportsFloat | typing.SupportsIndex, centre: typing.SupportsFloat | typing.SupportsIndex = 0.0, hull_offset: typing.SupportsFloat | typing.SupportsIndex = 0.0, draft: typing.SupportsFloat | typing.SupportsIndex = 0.0, strips: collections.abc.Sequence[typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(5)"]] = [], size: typing.SupportsFloat | typing.SupportsIndex = 0.0, ripple_size: typing.SupportsFloat | typing.SupportsIndex = 0.0, waves: str = 'strips', sections: collections.abc.Sequence[typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(4)"]] = [], prismatic: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579) -> None:
        """
        `patch` is the patch of the ocean's wake field that is hers. length: overall (m). half_length, half_beam, centre: her footprint at the water and how far ahead of her origin its centre lies. hull_offset: a catamaran's hulls lie this far to either side (0 = one hull). mass (kg) is what makes her waves. strips: her weight along her hulls as (x ahead, z to starboard, share, radius, half length); empty = laid out from the footprint, as a load that reaches `draft` m down (0 = resting on the surface: a deep hull then throws short steep waves no ship makes). size: her patch's side (0 = 20 lengths, 30..120 m). ripple_size: the window her waves are kept in (0 = 10 lengths, at least 16 m).
        
        waves: how her hull makes her waves. 'strips' (the default) and 'line' bear down with her weight; 'thickness' pushes the water aside with her shape, a displacement ship's (thin-ship theory): her sectional area curve, cut into stretches of equal area change, each a source of -U dA m3/s at her surge U, so the water stands up at her bow, sinks along her shoulders and rises at her stern. sections: that curve as (x ahead, the immersed area of her whole section m2, her draft there, her half-breadth at the water), stern to bow; empty = a trapezoid of `prismatic` (C_p) over her footprint, 0.97 of 2 half_beam x draft amidships.
        """
    def clear(self) -> None:
        """
        Empty her patch and forget where her producers were (after she is placed elsewhere).
        """
    def put(self, name: str, at: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], velocity: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], radius: typing.SupportsFloat | typing.SupportsIndex, foam: typing.SupportsFloat | typing.SupportsIndex = 0.0, aeration: typing.SupportsFloat | typing.SupportsIndex = 0.0, turbulence: typing.SupportsFloat | typing.SupportsIndex = 0.0, lane: typing.SupportsFloat | typing.SupportsIndex = 0.0, push: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        A source of any other producer of hers (a paddle's blade): after update(), every frame it is at work.
        """
    def update(self, dt: typing.SupportsFloat | typing.SupportsIndex, origin: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], forward: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], velocity: typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], propulsors: collections.abc.Sequence[tuple[str, typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], typing.Annotated[collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], "FixedSize(3)"], typing.SupportsFloat | typing.SupportsIndex, bool]] = []) -> None:
        """
        After the vessel has moved: place her patch and add this frame's sources. origin: her origin at the water; forward: her bow's way; velocity: hers over the ground (m/s). propulsors: (name, position of its disc or nozzle, the force it puts on her in N, its radius, is it a jet) for each one at work.
        """
    @property
    def air(self) -> float:
        """
        Scales the air her propulsors take down (1 = as computed).
        """
    @air.setter
    def air(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bow(self) -> dict:
        """
        waves='thickness': her bow wave at the last update: froude (on her bow's draft), height (m), unsteady (else overturning), landing (m/s, the speed its broken water meets the sea at), breaking (0..1, as drawn).
        """
    @property
    def bow_foam(self) -> bool:
        """
        waves='thickness': her bow wave breaking (default True). Its height from Noblesse et al. (J. Fluid Mech. 600, 2008): unsteady at U^2/2g below the regime boundary 4.4 tan a / cos a = 1 + F, an overturning sheet above it; its broken water lands at sqrt(2 g Z_b) and takes air down as a plunging jet does. Laid along her entry, moving out with her first divergent crest.
        """
    @bow_foam.setter
    def bow_foam(self, arg0: bool) -> None:
        ...
    @property
    def height_mask(self) -> int:
        """
        The ocean cascades a propulsor's depth is read against (default 0b011).
        """
    @height_mask.setter
    def height_mask(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def lanes(self) -> bool:
        """
        The lane of turbulent water each hull drags astern, smooth among the chop (default True).
        """
    @lanes.setter
    def lanes(self, arg0: bool) -> None:
        ...
    @property
    def report(self) -> dict:
        """
        Each propulsor's figures at the last update.
        """
    @property
    def ripple_size(self) -> float:
        ...
    @property
    def segments(self) -> list:
        """
        waves='thickness': her stretches as (x ahead, dA m2 gained toward her bow, half length, spread across, draft), stern to bow.
        """
    @property
    def size(self) -> float:
        ...
class VoxelGrid:
    """
    Voxel-hash spatial index. O(1) insert, nearest-neighbour queries over the 27 surrounding voxels. Use voxelSize >= search radius for exact results.
    """
    def __init__(self, voxel_size: typing.SupportsFloat | typing.SupportsIndex, max_points_per_voxel: typing.SupportsInt | typing.SupportsIndex = 20, min_spacing: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        ...
    def clear(self) -> None:
        ...
    def collect(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Return all stored points as (N,3) float32 numpy array.
        """
    def collect_voxel_centers(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        Return one centre point per occupied voxel as (N,3) float32 numpy array.
        """
    def insert(self, point: Vector3) -> bool:
        """
        Insert a single Vector3. Returns True if stored (passed cap + spacing).
        """
    def insert_array(self, points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> int:
        """
        Insert an (N,3) float32 array. Returns number of points actually stored.
        """
    def nearest(self, query: Vector3, max_dist: typing.SupportsFloat | typing.SupportsIndex) -> typing.Any:
        """
        Nearest stored point within max_dist. Returns Vector3 or None.
        """
    @property
    def empty(self) -> bool:
        ...
    @property
    def size(self) -> int:
        ...
    @property
    def voxel_count(self) -> int:
        ...
    @property
    def voxel_size(self) -> float:
        ...
class VulkanRenderer:
    shadow_map_enabled: bool
    tone_mapping: ToneMapping
    def __init__(self, canvas: Canvas) -> None:
        """
        Deferred (RasterFirst) Vulkan renderer. Pass a headless Canvas created with vsync=False.
        """
    def add_view(self, camera: Camera, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> int:
        """
        Attach a persistent extra view. Every render() then produces the primary AND every added view from one scene build, in a single queue submission — N viewpoints of the SAME simulated instant, which N render() calls cannot give. Each view has its own G-buffer, temporal history and camera state; acceleration structures, lights, materials and probe GI are shared.
        
        Views are PERSISTENT: this call drains the device and allocates a full deferred chain, while rendering an existing view every frame is cheap. Do NOT add and remove per frame.
        
        Secondary views are deliberately plainer than the primary — native resolution with the built-in temporal resolve, no DLSS/FSR, no occlusion culling, no UI overlay, no depth of field, no lens or sensor model. They are measurement cameras, not the display.
        
        Returns a handle (> 0), or 0 if the view could not be created — notably when render() has not run yet, since a view shares the primary's render pass and pipelines.
        """
    def admitted(self, mesh: Object3D) -> bool:
        """
        Whether the mesh's admission has landed: it has renderer entries (its BLAS, its textures uploaded, its rows written), so showing it is a flip of its visibility and nothing more. A mesh added hidden with resident = True is admitted over the frames after it was added; until this says True, showing it pays that admission on the frame of the show. A streamed world shows a prefetched cell once its meshes are admitted. False for a mesh the renderer holds no entries for (not rendered yet, removed, or hidden before its first render without resident). As of the last render().
        """
    def camera_cut(self) -> None:
        """
        The camera jumps with the next render() (a film cut, another seat): drop what is remembered of the last picture, on every view. Unlike reset_temporal_history() it does not wait for the device, and the light probes stay.
        """
    def deferred_volumetrics(self) -> tuple[float, float]:
        """
        (density, anisotropy) as last set.
        """
    def disable_clouds(self) -> None:
        """
        Turn the volumetric cloud layer off (default).
        """
    def disable_frame_interop(self, view: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        """
        Release this view's frame-interop exports. Close the importing tensors FIRST (FrameTensors.close() does both in the right order) — freeing the Vulkan allocation under a live CUDA mapping reports as nothing at all.
        """
    def disable_height_fog(self) -> None:
        """
        Turn near-field height fog off (default).
        """
    def disable_vertex_interop(self, mesh: Mesh) -> None:
        """
        Release the exports and return the mesh to the CPU attribute path. STOP the foreign writes first — nothing here can wait on a CUDA stream. Close the importing VkInteropArrays before calling this.
        """
    def dump_memory_stats(self, tag: str = 'python') -> None:
        """
        Print the renderer's GPU memory report to stderr, prefixed with `tag`: each heap's usage against its budget, then where the geometry buffers landed per class (device-local, the BAR window, or system memory). Deforming geometry (skinned, tet, grass) in the system-memory column means its deform pass crosses PCIe every frame. THREEPP_VK_MEMDUMP=1 prints the same report after init, after each structural scene build and at frame 8.
        """
    def enable_frame_interop(self, view: typing.SupportsInt | typing.SupportsIndex = 0, channels: collections.abc.Iterable = ('color', 'depth')) -> list:
        """
        Export this view's per-frame images as CUDA-importable buffers and arm the device-to-device copies that fill them.
        
        channels: any of 'color', 'depth', 'normal', 'motion', 'ids', 'albedo', 'splat_depth' (or FrameChannel values). view=0 is the primary; anything else must be a live add_view handle.
        
        Returns a list of dicts, one per EXPORTABLE channel — duplicates collapse and unexportable ones are skipped ('splat_depth' while the AOV is unallocated — neither set_splat_depth_aov nor the overlay-occlusion latch), so match on the 'channel' key. Each dict carries handle, size_bytes, width, height, bytes_per_pixel and (for 'color') bgra. An EMPTY list means nothing could be exported: before the first render(), on a stale view handle, or on a device with no external-memory extension (one line on stderr) — the fallback is the read_* host readback path.
        
        CALL IT AFTER THE FIRST render(): the exports are sized from the G-buffer / swapchain extents, which exist only once a frame has run.
        
        SYNC: render() -> sync_frame_interop() -> read the tensors -> next render(). Host ordering is the only cross-API synchronization; there is no shared semaphore. The buffers hold zeros until the next render() copies into them. Inside canvas.animate, sync_frame_interop() ends the frame: render a HUD or pane before it.
        
        SINGLE-BUFFERED: the tensors are live views of renderer memory that the next render() overwrites. Clone what you need to keep.
        
        INVALIDATION: a resize, render_scale, gbuffer MSAA or splat_depth_aov toggle, or removing the view DISABLES interop for that view (one warning on stderr) rather than reallocating under a live import — re-enable and re-import. The handles are OS handles owned by the RENDERER: import them, never CloseHandle them from Python.
        """
    def enable_particle_field_interop(self, field: ParticleField, device_copy: collections.abc.Callable[[], None]) -> typing.Any:
        """
        Export an Ownership.Interop ParticleField's positions allocation and arm the per-frame device-to-device copy that fills it.
        
        Returns (os_handle, size_bytes) — or, when the field was created with Config.attributes, (os_handle, size_bytes, attr_handle, attr_size_bytes): the second allocation is the per-particle vec4 appearance buffer (rgb = linear HDR radiance), imported and written exactly like the positions and snapshotted by the same per-frame copy. Or None when the device has no external-memory extension — in which case the field is left in host_fallback() and submit() is legal on it, so the caller drops to the HostRing path rather than failing.
        
        CALL IT AFTER THE FIRST render(): the field's device state and this renderer's field pass are both created on the frame the field is first seen, so this returns None until then — render once, then enable.
        
        device_copy() runs INSIDE render(), once per frame, pre-record, and MUST BE SYNCHRONOUS (wp.copy(...) then wp.synchronize_device(device) as the last statement, or cuMemcpyDtoDAsync + cuStreamSynchronize). That host ordering is the only thing sequencing the foreign write against the frame that reads it — there is no shared semaphore.
        
        The handle is an OS handle owned by the RENDERER (a Win32 NT handle on Windows): import it, but never CloseHandle it from Python. The layout is ParticlePos — 16-byte xyzw slots, byte-identical to wp.vec4 and to PxVec4 — and w < 0 is the DEAD sentinel every consumer tests. size_bytes is the ALLOCATION size and may exceed capacity*16.
        
        Liveness is the sim's job here: set_live_count(capacity) once and let the kernel write w < 0 for dead slots. An Interop field forfeits reproducibility and every emitter-derived feature (age fade, size taper, colour ramp, surface landing) — it is positions, a radius and an orientation set, and that is the whole model.
        """
    def enable_vertex_interop(self, mesh: Mesh, on_frame: collections.abc.Callable[[], None], validate: bool = True, stable_correspondence: bool = True) -> typing.Any:
        """
        Export mesh.geometry's position + normal buffers for a foreign GPU producer and arm the per-frame device write that fills them.
        
        Returns ((pos_handle, pos_bytes), (nrm_handle, nrm_bytes)) or None.
        
        POLL IT: the renderer's record for a mesh is created on the frame the mesh is first drawn, so this returns None until after the first render() — call render() once, then enable.
        
        FIXED-CAPACITY ALLOCATION, VARIABLE DRAW: a producer whose triangle count varies allocates its maximum once and publishes the live count with set_draw_range — the raster path clamps to the range, the BLAS is built over [0, start + count), and the interop copies are trimmed to match, so no degenerate tail is needed. Changing an attribute's count after enabling DISABLES interop for that mesh (with a warning on stderr) rather than tearing down memory CUDA has imported.
        
        on_frame() runs INSIDE render(), once per frame while the mesh is visible, post-fence and pre-record, and MUST BE SYNCHRONOUS: every kernel writing the exported buffers has to have completed when it returns (wp.synchronize_device(device) as the last statement). That host ordering is the only thing sequencing the foreign write against the frame that reads it — there is no shared semaphore.
        
        The handles are OS handles owned by the RENDERER (Win32 NT handles on Windows): import them, but never CloseHandle them from Python — disable_vertex_interop / renderer teardown releases them. The layout is tightly-packed float xyz (12-byte stride, wp.vec3), and *_bytes is the ALLOCATION size, which may exceed count*12 — write only the real range.
        
        validate=True (default) runs a GPU finiteness pass over the exported positions each frame, rewriting non-finite vertices as degenerates. Leave it on unless the producer is trusted: a NaN reaching the BLAS build is a device-lost (GPU reset) on NVIDIA, not an error return.
        
        stable_correspondence=True (default) means vertex i is the SAME surface point every frame (a deforming fixed-topology mesh — cloth, a soft body); per-vertex motion vectors then come from the previous frame's positions. Pass False for a producer that RE-TRIANGULATES each frame (a marching-cubes soup: one changed cell shifts every later vertex slot) — that history is noise there, so the mesh reprojects as world-static and the temporal passes (TAA/upscaler, reflection denoiser) stop flickering on the regions that changed.
        """
    def flush_pixels(self) -> numpy.typing.NDArray[numpy.uint8] | None:
        """
        The frame a deferred read_pixels() still has queued, or None.
        """
    def frame_interop_active(self, view: typing.SupportsInt | typing.SupportsIndex = 0) -> bool:
        """
        Is this view's frame interop still armed? False after an invalidation (a resize, render_scale, ...) tore the exports down — the one way to notice without reading stderr. FrameTensors.stale is this, negated.
        """
    def hide_view(self, handle: typing.SupportsInt | typing.SupportsIndex) -> bool:
        """
        Back to a measurement camera: still rendered, still readable, no longer drawn into the frame.
        """
    def last_motion(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        The motion vectors of the last rendered frame, as read_motion returns them, without rendering again: (H, W, 2) float32 in pixels.
        """
    def path_trace(self, scene: Object3D, camera: Camera, samples: typing.SupportsInt | typing.SupportsIndex = 1024, samples_per_frame: typing.SupportsInt | typing.SupportsIndex = 16, max_bounces: typing.SupportsInt | typing.SupportsIndex = 6, firefly_clamp: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsInt | typing.SupportsIndex = 0, height: typing.SupportsInt | typing.SupportsIndex = 0, dome_port: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> numpy.typing.NDArray[numpy.float32]:
        """
        Blocking form: begin a session, render() until `samples` per pixel are in, read and stop. Returns (H, W, 3) float32 linear RGB, top row first; (0, 0, 3) when no frame added samples. See path_trace_begin for what the trace models.
        """
    def path_trace_begin(self, samples_per_frame: typing.SupportsInt | typing.SupportsIndex = 8, max_bounces: typing.SupportsInt | typing.SupportsIndex = 6, firefly_clamp: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsInt | typing.SupportsIndex = 0, height: typing.SupportsInt | typing.SupportsIndex = 0, dome_port: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Start (or restart) a progressive path trace of the primary view over the scene the frame renders: every frame drawn while the session is active adds samples_per_frame camera paths per pixel, read back with path_trace_read(). width, height: the picture's own extent (0 = the canvas's, whatever the render scale), which may be larger than the window or the screen; a picture of another shape keeps the camera's vertical field. A frame traces a band of rows no larger than the frame, so path_trace_samples counts whole passes and path_trace_progress the rows of the pass in progress too. dome_port: a dome port's radius about the lens (m, 0 = none): every camera ray starts where it leaves the dome, so a camera at the waterline traces the over-under picture. The frame on screen is untouched. Converges over a still scene only (pin the sim time); stepping the scene between frames averages over what it does (motion blur). A renderer's first session compiles the trace's pipeline: about 10 s where the driver has not cached it, a fraction of a second afterwards. Raises RuntimeError without ray_tracing.
        """
    def path_trace_read(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        The averaged picture so far as (H, W, 3) float32 linear RGB, top row first, at the session's extent; (0, 0, 3) before the first pass. Drains the device.
        """
    def path_trace_read_rgb(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        The averaged picture so far through the renderer's display transform (white balance, the frame's exposure, tone_mapping, sRGB, the colour grade; not the bloom) as (H, W, 3) uint8, top row first, as read_pixels() gives a frame; (0, 0, 3) before the first sample. Drains the device.
        """
    def path_trace_stop(self) -> None:
        """
        End the session; render() adds no more samples.
        """
    def path_trace_to_file(self, scene: Object3D, camera: Camera, path: os.PathLike | str | bytes, samples: typing.SupportsInt | typing.SupportsIndex = 1024, samples_per_frame: typing.SupportsInt | typing.SupportsIndex = 16, max_bounces: typing.SupportsInt | typing.SupportsIndex = 6, firefly_clamp: typing.SupportsFloat | typing.SupportsIndex = 0.0, width: typing.SupportsInt | typing.SupportsIndex = 0, height: typing.SupportsInt | typing.SupportsIndex = 0, dome_port: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> bool:
        """
        The one-liner: trace `samples` per pixel of the current view and write the picture (.png / .jpg / .bmp by extension) through the renderer's display transform, as save_frame would a frame. False when no frame added samples.
        """
    def probe_grid(self) -> typing.Any:
        """
        The probe-GI grid as a dict: 'origin' (the first probe's world position), 'spacing', 'dims' (x, y, z), and 'sh', float32 (N, 5, 4): per probe the SH-L1 irradiance rows L00, L1x, L1y, L1z (rgb) with validity, update count and two statistics in column 3, then the sky openness (SH-L1 of 1 where a ray reached the sky, 0 where it met something). Probe (i, j, k) is row i + dims[0]*(j + dims[1]*k), at origin + (i, j, k)*spacing. None before the grid is fitted. Full device sync.
        """
    def read_albedo(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.uint8]:
        ...
    def read_aovs_typed(self, scene: Object3D, camera: Camera, aovs: collections.abc.Sequence[str] = ['rgb', 'depth', 'normals', 'instance_ids']) -> dict:
        """
        Render ONCE and read every requested AOV from that same frame, each as its natural dtype: depth (H,W) f32 · normals (H,W,3) f32 · instance_ids (H,W) u32 · motion (H,W,2) f32 · rgb (H,W,3) u8 · albedo (H,W,4) u8 (linear rgb + metalness). The efficient multi-AOV entry point. rgb has the canvas's size and the others the render size: set render_scale = 1.0 first for arrays of one shape.
        """
    def read_class_ids(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.uint32]:
        """
        Semantic class ids as (H, W) uint32 (0..255; 0 = unset). Tag objects with set_class_id() to get semantic segmentation alongside the instance ids.
        """
    def read_depth(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.float32]:
        """
        Depth as (H, W) float32: each pixel's PLANAR view-space depth, its distance along the camera's viewing axis in scene units, as a depth map has it (the convention OpenCV, posed-splat and world-model inputs expect), not the length of the pixel's ray: a wall facing the camera reads one value edge to edge. An orthographic camera's depth is decoded as such (linear in the depth buffer). For a perspective camera a point cloud follows from camera_intrinsics: X = (u - cx) * Z / fx, Y = (v - cy) * Z / fy, Z = depth (u, v = the pixel's column and row); that pinhole recipe does not apply to an orthographic camera. Background reads as the camera far plane. Full 32-bit precision (native D32 read).
        """
    def read_event_camera_visualisation(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        The detector's accumulator image as (H, W) uint8 at the SENSOR
        resolution, row 0 = top: 255 = positive (brightening) event,
        0 = negative, 128 = no event, decaying back toward 128 at the
        `decay` rate. Empty array while the event camera is off. Two
        renderer frames of latency (it reads the oldest ring slot, which
        the in-flight fences guarantee complete — no device wait).
        """
    def read_event_stream(self, max_events: typing.SupportsInt | typing.SupportsIndex = 1000000) -> tuple[numpy.typing.NDArray[numpy.int64], bool]:
        """
        The sparse event stream of the last completed detector frame as
        ((N, 4) int64, overflowed): columns are x, y (image convention,
        row 0 = top), polarity (+1 brightening / -1 darkening) and t_us.
        `overflowed` is True when the GPU append list saturated and events
        were dropped — the same failure mode a real sensor's readout has.
        
        t_us is sub-frame interpolated: log intensity is taken to ramp
        linearly between two consecutive detector frames and each threshold
        crossing is stamped where it crosses, so one frame's events span
        (previous frame_time_us, this one] rather than sharing a value.
        Rows come back sorted ascending by (t_us, y, x, polarity) — time
        order like a real readout, and deterministic despite the GPU's
        atomic append order being scheduler-dependent.
        """
    def read_gbuffer_aov_raw(self, aov: str, view: typing.SupportsInt | typing.SupportsIndex = 0) -> typing.Any:
        """
        The raw bytes of one G-buffer attachment of the last rendered frame as (H, W, bytes_per_pixel) uint8, or None. Inside canvas.animate the read ends the frame, as read_pixels() does. No decode: this is the host readback the zero-copy frame-interop path is checked byte-for-byte against. Applications want read_depth / read_instance_ids / read_aovs_typed instead.
        """
    def read_instance_ids(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.uint32]:
        """
        Stable per-pixel instance ids as (H, W) uint32. 0 = sky / no hit; otherwise a per-object id that persists across frames and visible-set changes (no hashing, no collisions). Auto-assigned; override with set_instance_id().
        """
    def read_motion(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.float32]:
        """
        Screen-space motion vectors as (H, W, 2) float32, in pixels (previous - current surface position; +x rightward, y down-positive). RENDERS the scene first, one frame, and returns the motion of that frame: what moved since the frame before it. To measure the frame a step loop just rendered, call last_motion() after its render(); a read_motion() there draws the unmoved scene again and reads 0.
        """
    def read_normals(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.uint8]:
        ...
    def read_normals_float(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.float32]:
        """
        World-space unit normals as (H, W, 3) float32, components in [-1, 1] (full precision; read_normals() stays the 8-bit visualisation).
        """
    def read_pixels(self, deferred: bool = False) -> numpy.typing.NDArray[numpy.uint8] | None:
        """
        Final shaded RGB of the last render as (H, W, 3) uint8. deferred=True queues the read and returns the frame the previous deferred call queued (None the first time): the same pictures one call late, without waiting for the GPU, which then draws one frame while Python builds the next. flush_pixels() returns the one still queued after the last render. Headless canvases only gain from it.
        """
    def read_scene_pixels(self) -> numpy.typing.NDArray[numpy.uint8]:
        """
        Last captured scene-only RGB (post-TAA, pre-overlay; no sprite/ImGui) as (H, W, 3) uint8. Requires scene_capture=True.
        """
    def read_segmentation(self, scene: Object3D, camera: Camera) -> numpy.typing.NDArray[numpy.uint8]:
        ...
    def read_view_rgb_pixels(self, handle: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.uint8]:
        """
        This view's most recent frame as (H, W, 3) uint8, TOP-LEFT origin — the same convention as read_pixels. Reads the view's own colour image, never the swapchain. An unknown handle gives an empty (0, 0, 3) array.
        """
    def refine_displacement(self) -> None:
        """
        Re-refine the displaced meshes around the camera of the next frame.
        """
    def remove_view(self, handle: typing.SupportsInt | typing.SupportsIndex) -> bool:
        """
        Destroy the view and free everything it owns. False for an unknown handle. Handles are never reused, so a stale one is inert rather than dangerous.
        """
    def render(self, scene: Object3D, camera: Camera) -> None:
        """
        Draw one frame. Inside canvas.animate it is the frame the loop shows; outside one, the call draws a whole frame of its own. A still whose temporal passes (TAA and upscaling, denoiser, probe GI) should settle takes several calls: threepp.capture.render(..., frames=N) is that loop.
        """
    def render_aov(self, scene: Object3D, camera: Camera, aov: str) -> numpy.typing.NDArray[numpy.uint8]:
        """
        Render and return a G-buffer AOV as (H, W, 3) uint8: 'rgb' | 'normals' | 'segmentation' | 'albedo' | 'motion'.
        """
    def render_aovs(self, scene: Object3D, camera: Camera, aovs: collections.abc.Sequence[str] = ['rgb', 'normals', 'segmentation']) -> dict:
        """
        Render the requested AOVs and return {name: (H, W, 3) uint8}.
        """
    def reserve_entry_slots(self, entries: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Size the slot pool (the entry-indexed GPU buffers stable entry slots write into) for at least `entries` mesh entries, one per mesh and one per InstancedMesh instance. A streamed world that knows how much it will hold at once calls it before it streams: the first scene build lays the pool out at that size, or the next slot edit grows it there, instead of growing as it fills. Never shrinks the pool. tlas_stats['slot_capacity'] says what it holds.
        """
    def reset_sensor_noise(self) -> None:
        """
        Restart the noise sequence -- call on episode reset so two episodes with the same seed produce the same frames.
        """
    def reset_temporal_history(self) -> None:
        """
        Restart every temporal accumulator on every view; takes effect on the next render(). After a streaming scene has settled: reset, skip one frame, then record replayable frames.
        """
    def save_frame(self, scene: Object3D, camera: Camera, path: os.PathLike | str | bytes) -> None:
        """
        Render one frame of the scene as it is now and write it to path (.png, .jpg or .bmp).
        """
    def scan_lidar(self, origins: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], directions: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], params: LidarParams = ...) -> dict:
        """
        Trace an arbitrary beam table in ONE dispatch: origins (N,3) + unit directions (N,3) -> the same dict of numpy arrays as PathTracedLidarSensor.scan(), row i belonging to beam i (x samples_per_beam x max_returns when those are raised; return_no > 0 is the real-return predicate), with the key 'clean' too when params.paired_clean_trace is set. render() the scene once first. Use this when the beams do not follow a single pose - e.g. scoring an object from a ring of viewpoints in one round trip.
        """
    def set_auto_exposure_range(self, min_ev: typing.SupportsFloat | typing.SupportsIndex, max_ev: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        EV clamp for auto-exposure relative to linear 1.0 (default -3 to +3).
        """
    def set_auto_exposure_speed(self, ev_per_second: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        Adaptation speed in EV/s (default 2.0). Darkening is applied at 0.5× speed.
        """
    def set_camera_exposure(self, aperture: typing.SupportsFloat | typing.SupportsIndex = 16.0, shutter: typing.SupportsFloat | typing.SupportsIndex = 0.00800000037997961, iso: typing.SupportsFloat | typing.SupportsIndex = 100.0) -> None:
        """
        Camera exposure triplet (used while physical_camera is on): f-number, shutter seconds, ISO.
        """
    def set_chromatic_aberration(self, enabled: bool = True, red: typing.SupportsFloat | typing.SupportsIndex = 0.0, blue: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Lateral (transverse) chromatic aberration: the red / blue image is magnified about the principal point by (1 + red) / (1 + blue) relative to green; typical lenses sit around +-0.001..0.004. Composes with the lens distortion and the fisheye. Green is untouched (bit-identical), and the AOV labels follow it. Default off.
        """
    def set_class_id(self, object: Object3D, class_id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Tag an object with a semantic class id (0..255) for read_class_ids(). Objects sharing a class id share a semantic label.
        """
    def set_clear_color(self, color: Color, alpha: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        ...
    def set_clouds(self, coverage: typing.SupportsFloat | typing.SupportsIndex = 0.44999998807907104, density: typing.SupportsFloat | typing.SupportsIndex = 1.0, bottom_y: typing.SupportsFloat | typing.SupportsIndex = 600.0, top_y: typing.SupportsFloat | typing.SupportsIndex = 1400.0, wind: Vector3 = ..., evolve_speed: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Enable the volumetric cloud layer. coverage 0..1 (0=clear, 1=overcast); density multiplier, 1 = a fair-weather cumulus; bottom_y/top_y the mean world Y of the cloud bases and tops, which drift by up to 12 % of the layer's thickness; wind m/s xz drift; evolve_speed shape churn rate.
        """
    def set_color_grade(self, lift: Vector3 = ..., gamma: Vector3 = ..., gain: Vector3 = ..., saturation: typing.SupportsFloat | typing.SupportsIndex = 1.0, contrast: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Lift/gamma/gain wheels + saturation + contrast, baked into a 33^3 LUT applied after the tone map. Defaults = identity = off.
        """
    def set_deferred_volumetrics(self, density: typing.SupportsFloat | typing.SupportsIndex, anisotropy: typing.SupportsFloat | typing.SupportsIndex = 0.550000011920929) -> None:
        """
        Spot lights' beams in clear air: ray-marched single scattering through a uniform thin haze. density: the scattering coefficient (1/m), 0 = off, no cost. With scene.set_fog_exp2 the beams appear by themselves; with set_height_fog alone they need this.
        """
    def set_displacement_detail(self, pixel_edge: typing.SupportsFloat | typing.SupportsIndex, min_edge: typing.SupportsFloat | typing.SupportsIndex = 0.009999999776482582) -> None:
        """
        Refine meshes with a material displacement_map around the camera: split edges until none is longer than pixel_edge output pixels (nor min_edge metres) where the relief would show. 0 (default) = off, only the mesh's own vertices move.
        """
    def set_emissive_casts_light(self, object: Object3D, casts_light: bool) -> None:
        """
        casts_light=False: the object's emissive glows but is not a light. It still shows on its surface, in reflections and through glass, and lights what is near it through the diffuse GI bounce, but it leaves the emitter list that ReSTIR DI and the emitter NEE sample (a shadow ray per sample, rebuilt on the CPU whenever the mesh moves). For a faint self-glow over many small triangles that list is nearly all cost. Keyed by object id; may be called before the object is added. Default True.
        """
    def set_event_camera_params(self, threshold: typing.SupportsFloat | typing.SupportsIndex = 0.15000000596046448, decay: typing.SupportsFloat | typing.SupportsIndex = 0.8500000238418579, min_luma: typing.SupportsFloat | typing.SupportsIndex = 0.004999999888241291, max_events_per_pixel: typing.SupportsInt | typing.SupportsIndex = 5, frame_time_us: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        """
        Contrast threshold in log-intensity units (0.15 fires on almost any
        edge, 0.30 only on hard ones), the visualisation's per-frame decay
        toward mid-grey, the luma floor that stops log() exploding in the
        shadows, the per-pixel event cap, and the microsecond clock for THIS
        frame's sample.
        
        Drive `frame_time_us` EVERY frame from a monotone sim clock (a
        wall-clock stamp is not reproducible). The detector remembers the
        previous value and interpolates each event's timestamp linearly
        between the two — the ESIM model — so a frame's events spread across
        (previous, this] instead of sharing one stamp. Left at its default the
        interval is empty and every event carries 0, an obviously-unstamped
        stream rather than a plausible wrong one. The call only stores a
        struct, so per-frame is cheap.
        """
    def set_event_camera_resolution(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Pin the sensor's native resolution (0, 0 tracks the swapchain).
        Clamped to [16, swapchain]. A real DVS is coarse — 640x480 is
        Prophesee Gen3/4 territory — and a coarser detector is also less
        readback and less compute.
        """
    def set_fog_water_surface_y(self, y: typing.SupportsFloat | typing.SupportsIndex) -> None:
        """
        World-Y of the water surface: murk applies below it, the air medium above it. 1e30 (default) = no waterline.
        """
    def set_height_fog(self, density: typing.SupportsFloat | typing.SupportsIndex = 0.019999999552965164, base_y: typing.SupportsFloat | typing.SupportsIndex = 0.0, falloff: typing.SupportsFloat | typing.SupportsIndex = 80.0, noise_amount: typing.SupportsFloat | typing.SupportsIndex = 0.6000000238418579, top_noise: typing.SupportsFloat | typing.SupportsIndex = 0.0, top_noise_scale: typing.SupportsFloat | typing.SupportsIndex = 150.0, top_noise_speed: typing.SupportsFloat | typing.SupportsIndex = 4.0) -> None:
        """
        Enable near-field heterogeneous height fog. density = sigma_t at base_y; base_y world-Y; falloff exponential height scale (m); noise_amount 0=smooth..1=fully noise-modulated (froxels only). top_noise > 0 displaces base_y by up to that many metres with a drifting 3D noise of top_noise_scale-metre features, in the surface fog and the sun's march at any distance; top_noise_speed is its in-place evolution in m/s. The field drifts with the cloud wind.
        """
    def set_instance_id(self, object: Object3D, instance_id: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Assign a specific stable instance id (0..65535) to an object for the ids AOV. Overrides the auto-assigned id. Takes effect on the next render.
        """
    def set_lens_distortion(self, model: str = 'none', k1: typing.SupportsFloat | typing.SupportsIndex = 0.0, k2: typing.SupportsFloat | typing.SupportsIndex = 0.0, k3: typing.SupportsFloat | typing.SupportsIndex = 0.0, k4: typing.SupportsFloat | typing.SupportsIndex = 0.0, p1: typing.SupportsFloat | typing.SupportsIndex = 0.0, p2: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        OpenCV-compatible lens distortion. 'brown_conrady' takes cv2's (k1, k2, p1, p2, k3); 'fisheye' takes cv2.fisheye's (k1..k4). Applied to BOTH the displayed image and the AOV readback, so segmentation/depth labels stay aligned with the distorted pixels. 'fisheye' renders the camera's own pinhole (sharp centre, the camera's fov sets the fisheye's focal length) plus up to four side views for the wider field, resampled per output ray: full resolution, past 90 degrees off axis, at roughly 1.7x (139 deg, 16:9) to 2.5x (180 deg) extra pixels. Default 'none' (pinhole, zero cost).
        """
    def set_lens_softness(self, enabled: bool = True, sigma: typing.SupportsFloat | typing.SupportsIndex = 0.0010000000474974513) -> None:
        """
        The lens's blur over the whole picture, near and far alike: a Gaussian of standard deviation sigma, a fraction of the image height (0.001 = 1.1 px of 1080), so it looks the same at any resolution. 0.0005 is a sharp lens, 0.001 a small action camera's, 0.002 an old or wet one; at most 0.003. In linear light and before the sensor noise, whose grain stays as fine as the pixels. Set sharpen_strength to 0 with it. The AOV labels are not softened. Default off.
        """
    def set_rolling_shutter(self, enabled: bool = True, readout: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> None:
        """
        Rolling shutter: row y is read (y/(H-1) - 0.5) * readout frame intervals from the rendered instant, so moving things lean and propellers bend. readout is the row scan time as a fraction of the frame interval (0 = global shutter). Gathered from one frame along its motion vectors: an approximation that tears briefly at occlusion edges, and the sky (no motion vectors) does not shear. The AOV readback applies the same displacement, so labels stay on their pixels. Not applied to a 'fisheye' lens. Headless, step the scene once per render(): a second frame of an unchanged scene carries no motion. Default off.
        """
    def set_scissor(self, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_scissor_test(self, enabled: bool) -> None:
        ...
    def set_sensor_noise(self, enabled: bool = True, full_well: typing.SupportsFloat | typing.SupportsIndex = 20000.0, read_noise: typing.SupportsFloat | typing.SupportsIndex = 3.0, dark_current: typing.SupportsFloat | typing.SupportsIndex = 5.0, prnu_percent: typing.SupportsFloat | typing.SupportsIndex = 0.5, seed: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        """
        Shot/read/dark-current/PRNU sensor noise, in ELECTRONS, applied after the temporal resolve (TAA would otherwise average it away). Noise scales with the ISO from set_camera_exposure, as on a real sensor. Deterministic: the same seed replays the same frames. Default off.
        """
    def set_sensor_only_surfaces(self, enabled: bool) -> None:
        """
        Scene master switch for sensor-only surfaces (meshes from splats.make_sensor_mesh). OFF, the default, nothing at all sees them. ON, lidar beams hit them and the secondary views that ALSO ask (set_view_sensor_surfaces) rasterize them. The primary view never draws them either way, and no radiance trace — reflection, shadow, GI — has them in its cull mask: the real splats are what the picture shows.
        """
    def set_shadowed_lamps(self, spots: typing.SupportsInt | typing.SupportsIndex, points: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        How many spot and point lamps get a shadow map per frame (defaults 4 and 8, at most 8 and 16). Only lamps with cast_shadow get one, the strongest near the camera first. Without ray tracing a lamp without a map casts no shadow.
        """
    def set_size(self, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        """
        Resize the renderer's framebuffer/swapchain — call this from canvas.on_window_resize together with updating the camera aspect.
        """
    def set_splat_depth_aov(self, mode: str) -> None:
        """
        Ask for the Gaussian-splat depth AOV: 'off', 'expected' (the transmittance-weighted mean view distance) or 'median' (the front of the cloud — what an occlusion test wants). A SETUP knob: turning it on or off reallocates the render targets, so call it once before the loop, not per frame. Changing only the statistic reallocates nothing. Primary view only.
        """
    def set_stable_correspondence(self, mesh: Mesh, stable: bool) -> None:
        """
        enable_vertex_interop's stable_correspondence switch for the HOST attribute path (update_attribute). stable=False for a mesh re-uploaded every frame as a re-triangulated soup (marching cubes): its vertex slots are not the same surface points frame to frame, so per-vertex motion vectors are noise and the temporal passes boil wherever the soup changed. The mesh then reprojects as world-static. Remembered per geometry; may be called before the first render.
        """
    @typing.overload
    def set_underwater_murk(self, density: typing.SupportsFloat | typing.SupportsIndex, color: Color = ..., chromatic: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Enable underwater murk (below fog_water_surface_y). density = sigma_t (1/m; 0 disables); color = inscatter tint. chromatic = 0 extinguishes red, green and blue alike: what is under water dims and keeps its hue. chromatic > 0 gives each channel its own extinction, density * (max(color) / channel)^chromatic (at most 8 * density), so the channel the colour holds most of keeps `density` and the others die sooner: what is under water moves to the water's hue with distance. 1 is a water that scatters all three alike.
        """
    @typing.overload
    def set_underwater_murk(self, extinction: Vector3, color: Color = ...) -> None:
        """
        Underwater murk with sigma_t per channel (1/m; red, green, blue). Off unless all three are positive.
        """
    def set_view_camera(self, handle: typing.SupportsInt | typing.SupportsIndex, camera: Camera) -> bool:
        """
        Repoint a view at a different camera. Treated as a CUT: the view's temporal history is dropped rather than reprojected across a discontinuity that never happened in world space.
        """
    def set_view_display_rect(self, handle: typing.SupportsInt | typing.SupportsIndex, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> bool:
        """
        Picture-in-picture: show this view inside the primary's frame with its top-left corner at (x, y) in window pixels. The image is already resolved, on the device and in the swapchain's format, so this is a single image copy in the frame's own command buffer — no readback, no upload, no texture, no second submission.
        
        1:1 ONLY: width/height must equal the size the view was added at, and a mismatch draws NOTHING rather than a filtered rescale. A rect running off the window edge is clipped. Composited after the scene capture and before the UI overlay, so ImGui and screen-space sprites still draw on top.
        """
    def set_view_sensor_surfaces(self, handle: typing.SupportsInt | typing.SupportsIndex, enabled: bool) -> bool:
        """
        Let ONE secondary view rasterize sensor-only surfaces. OFF by default for every view, because 'secondary' does not mean 'sensor': an RGB camera preview showing an untextured bake shell in front of the splats it approximates is a defect. A DEPTH consumer is the caller that turns it on. Takes effect only if set_sensor_only_surfaces(True) as well. False for an unknown handle, and for handle 0 — the primary never draws them.
        """
    def set_view_taa(self, handle: typing.SupportsInt | typing.SupportsIndex, enabled: bool) -> bool:
        """
        Temporal anti-aliasing on ONE view (0 = the primary). On by default. Off, the view rasterizes unjittered and its resolve passes the current frame through: no history, no sub-pixel lag, and no anti-aliasing. For sensor views scored against sub-pixel ground truth. The primary honours it only while DLSS and FSR are off. False for an unknown handle.
        """
    def set_viewport(self, x: typing.SupportsInt | typing.SupportsIndex, y: typing.SupportsInt | typing.SupportsIndex, width: typing.SupportsInt | typing.SupportsIndex, height: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_vignetting(self, enabled: bool = True, natural: typing.SupportsFloat | typing.SupportsIndex = 1.0, mechanical: typing.SupportsFloat | typing.SupportsIndex = 0.0, radius: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> None:
        """
        Lens vignetting, applied in linear light before the sensor noise (a dimmer corner carries relatively more shot noise, as on a real sensor). natural: 0..1 weight of the cos^4 law (1 = physical); mechanical: 0..1 fraction of the light the lens barrel clips at the farthest corner; radius: 0..1 normalised radius where that loss begins (1 = corner). Moves no pixel, so the AOV labels are unchanged. Default off.
        """
    def set_white_balance(self, temperature: typing.SupportsFloat | typing.SupportsIndex = 6500.0, tint: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> None:
        """
        Scene-illuminant white balance: Kelvin on the Planckian locus (6500 = neutral = off), tint green(-)/magenta(+).
        """
    def size(self) -> tuple[int, int]:
        ...
    def spray_parcels(self, field: ParticleField) -> int:
        """
        The parcels a spray (ParticleField.create_spray) had in the air two frames ago; 0 for any other field.
        """
    def sync_frame_interop(self) -> bool:
        """
        Block until the last submitted frame's interop copies have completed. Waits ONE frame fence, not the whole device: a single queue signals fences in submission order, so this retires every earlier frame too. False before the first frame.
        """
    def view_sensor_surfaces(self, handle: typing.SupportsInt | typing.SupportsIndex) -> bool:
        """
        Whether this view has asked for sensor-only surfaces.
        """
    def view_size(self, handle: typing.SupportsInt | typing.SupportsIndex) -> typing.Any:
        """
        Pixel size of a view's output as (width, height), or None if the handle is unknown.
        """
    def view_taa(self, handle: typing.SupportsInt | typing.SupportsIndex) -> bool:
        """
        Whether temporal anti-aliasing is on for this view.
        """
    def wait_for_virtualization(self) -> None:
        """
        Block until every cluster hierarchy being built has landed (and been written to the cache), for tests and films that want the same picture every run. A frame never waits on its own.
        """
    @property
    def auto_clear(self) -> bool:
        """
        False: the next render() draws over the picture already in the frame, as a 2D overlay through an OrthographicCamera does. That needs an open frame: both render() calls go inside canvas.animate / canvas.animate_once, and outside one it raises.
        """
    @auto_clear.setter
    def auto_clear(self, arg1: bool) -> None:
        ...
    @property
    def auto_exposure(self) -> bool:
        """
        Toggle automatic exposure / eye adaptation (default off). Drives tone-mapping exposure toward 18% gray for the scene's weighted-average luminance. tone_mapping_exposure is ignored while this is True.
        """
    @auto_exposure.setter
    def auto_exposure(self, arg1: bool) -> None:
        ...
    @property
    def bloom_clamp(self) -> float:
        """
        Bloom input clamp to stabilise flickery ultra-bright highlights. <=0 disables (default); typical 8-32.
        """
    @bloom_clamp.setter
    def bloom_clamp(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bloom_intensity(self) -> float:
        """
        Bloom strength. 0 disables; typical 0.2-0.8.
        """
    @bloom_intensity.setter
    def bloom_intensity(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def bloom_threshold(self) -> float:
        """
        Bright-pass cutoff (linear-HDR luma); higher = only the brightest glow. Typical 0.8-2.0.
        """
    @bloom_threshold.setter
    def bloom_threshold(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def camera_intrinsics(self) -> dict:
        """
        Pinhole intrinsics in RENDER-extent pixels (top-left origin, OpenCV convention) as a dict fx/fy/cx/cy/width/height. Pixel CENTRES are on integers, as in OpenCV and in the AOV arrays (array[v][u]): a centred camera has cx = (width - 1) / 2, cy = (height - 1) / 2. COLMAP / nerfstudio / 3D Gaussian splatting count from the pixel EDGE and want cx + 0.5, cy + 0.5. Derived from the camera's own film gauge and focal length -- set a real camera with `cam.film_gauge = 6.3; cam.set_focal_length(4.8)`. Valid after the first render.
        """
    @property
    def chromatic_aberration(self) -> dict:
        """
        Current chromatic-aberration settings as a dict.
        """
    @property
    def count_rays(self) -> bool:
        """
        Count the deferred shade's ray queries per frame by category into frame_timings (rays_sun, rays_soft_sun, rays_translucency, rays_fog, rays_gi, rays_reflections, rays_other, rays_total) and the alpha-cutout tests their shadow rays paid (shadow_alpha_tests). Off by default; off costs nothing, on, each pixel counts its rays and adds them up once at the end.
        """
    @count_rays.setter
    def count_rays(self, arg1: bool) -> None:
        ...
    @property
    def cutout_ray_cap(self) -> int:
        """
        A shadow ray counts as blocked once it has passed this many transparent texels of alpha-cutout surfaces (leaf cards). 0 (the default) is off, 15 the most.
        """
    @cutout_ray_cap.setter
    def cutout_ray_cap(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def cutout_ray_cap_from(self) -> float:
        """
        The distance from the eye from which cutout_ray_cap holds (0 = everywhere): nearer shadows are exact.
        """
    @cutout_ray_cap_from.setter
    def cutout_ray_cap_from(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def cutout_ray_distance(self) -> float:
        """
        Beyond this distance from the camera an alpha-cutout surface (a leaf card) is opaque to the rays that test cutouts (shadows, bounce light, ambient occlusion, probes, reflections): the first card a ray meets stops it, with no alpha test. What the camera sees of the surface itself keeps its holes. 0 (the default) is off.
        """
    @cutout_ray_distance.setter
    def cutout_ray_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def deferred_ao(self) -> bool:
        """
        Toggle ray-traced ambient occlusion / diffuse GI. Default on.
        """
    @deferred_ao.setter
    def deferred_ao(self, arg1: bool) -> None:
        ...
    @property
    def denoise(self) -> bool:
        """
        Toggle the deferred denoiser (SVGF + temporal). Default on; while dlss runs, DLSS Ray Reconstruction takes its place (dlss_ray_reconstruction). Off uses the deterministic 64-ray AO (noise-free, no GI colour) and no Ray Reconstruction.
        """
    @denoise.setter
    def denoise(self, arg1: bool) -> None:
        ...
    @property
    def depth_of_field(self) -> bool:
        """
        Thin-lens bokeh on the HDR scene (before bloom/TAA). CoC comes from the camera: set_camera_exposure's f-number (independent of physical_camera), FOV-derived focal length, focus_distance. Default off (zero cost).
        """
    @depth_of_field.setter
    def depth_of_field(self, arg1: bool) -> None:
        ...
    @property
    def displacement_frustum_limit(self) -> bool:
        """
        Refine fully only in the focus camera's view (plus 15 %); 8x coarser outside. Default True.
        """
    @displacement_frustum_limit.setter
    def displacement_frustum_limit(self, arg1: bool) -> None:
        ...
    @property
    def displacement_min_edge(self) -> float:
        ...
    @property
    def displacement_pixel_edge(self) -> float:
        ...
    @property
    def dlss(self) -> bool:
        """
        NVIDIA DLSS upscaler on/off (no-op / False if unavailable — see dlss_available). Setting True while unavailable prints the reason to stderr once per process.
        """
    @dlss.setter
    def dlss(self, arg1: bool) -> None:
        ...
    @property
    def dlss_available(self) -> bool:
        """
        True when DLSS was compiled in and NGX created its feature on this GPU.
        """
    @property
    def dlss_ray_reconstruction(self) -> bool:
        """
        NVIDIA DLSS Ray Reconstruction on/off (default on). Honoured only while dlss and denoise are both on; the feature is created on the next rendered frame, so this reads True from then on. Replaces the denoiser: one ray per denoised term, guided by the shade's albedo, normal, roughness and hit distance. Pays where the sun, GI, emitters or reflections are traced; a frame with nothing noisy to denoise only pays its resolve. Known gap: dense, noisy foliage resolves about 9 % brighter than the mean of its input. Its output moves with every NGX DLL update: set False for image baselines.
        """
    @dlss_ray_reconstruction.setter
    def dlss_ray_reconstruction(self, arg1: bool) -> None:
        ...
    @property
    def dlss_ray_reconstruction_available(self) -> bool:
        """
        True when DLSS runs and NGX reports Ray Reconstruction supported (driver + nvngx_dlssd.dll).
        """
    @property
    def downwash(self) -> Downwash:
        """
        The rotor downwash (threepp.Downwash) the water (MeshStandardMaterial.ripples), every GrassMesh and the Renderer-owned particle emitters react to, or None (the default). Read every frame: move a jet by editing its Source.
        """
    @downwash.setter
    def downwash(self, arg1: Downwash) -> None:
        ...
    @property
    def env_sun_color(self) -> typing.Annotated[list[float], "FixedSize(3)"]:
        """
        Integrated sun-disc energy (linear RGB irradiance, valid when env_sun_found).
        """
    @property
    def env_sun_direction(self) -> typing.Annotated[list[float], "FixedSize(3)"]:
        """
        Unit direction TOWARD the detected env sun (valid when env_sun_found). Use to align an explicit DirectionalLight with the HDRI.
        """
    @property
    def env_sun_extraction(self) -> bool:
        """
        Extract the HDRI sun into an analytic light (default on). Toggling rebuilds the environment on the next frame.
        """
    @env_sun_extraction.setter
    def env_sun_extraction(self, arg1: bool) -> None:
        ...
    @property
    def env_sun_found(self) -> bool:
        """
        True when the current environment has a detected sun disc.
        """
    @property
    def env_sun_policy(self) -> str:
        """
        'auto' (a scene DirectionalLight claims the sun role), 'always', or 'off'.
        """
    @env_sun_policy.setter
    def env_sun_policy(self, arg1: str) -> None:
        ...
    @property
    def event_camera_enabled(self) -> bool:
        """
        GPU DVS event detector on/off. Costs nothing while off. Toggling
        does a device-idle + image resize, so do it between shots, never
        mid-sequence.
        """
    @event_camera_enabled.setter
    def event_camera_enabled(self, arg1: bool) -> None:
        ...
    @property
    def event_camera_params(self) -> dict:
        """
        The detector's current parameters as a dict.
        """
    @property
    def event_camera_resolution(self) -> tuple[int, int]:
        """
        (width, height) the detector is actually running at.
        """
    @property
    def event_camera_source(self) -> str:
        """
        What the detector looks at. 'shaded' (default): a deterministic
        Lambert proxy of the raster G-buffer — directional lights +
        ambient + emissive, no specular / transmission / point lights /
        GI. Noise-free and jitter-free (a static scene emits nothing),
        but only silhouettes and diffuse texture fire: water glitter,
        backlit sails and light flashes are invisible to it. 'final': the
        presented frame — the same pixels read_pixels() returns, post
        TAA / upscale / tonemap — box-averaged to the sensor resolution
        (a DVS pixel integrates its photodiode area). Everything the
        picture shows fires; it inherits the picture's temporal residue
        (denoiser, auto-exposure drift) and TAA jitter stays on. A switch
        while enabled re-latches the per-pixel reference on the next
        frame (no burst). Ignored under events_only_mode.
        """
    @event_camera_source.setter
    def event_camera_source(self, arg1: str) -> None:
        ...
    @property
    def events_only_mode(self) -> bool:
        """
        Present the event visualisation INSTEAD of the shaded scene.
        Leave it off if you also want read_pixels()/AOVs from the same
        frames — the detector runs either way. Forces the 'shaded'
        event_camera_source (no final frame exists to read).
        """
    @events_only_mode.setter
    def events_only_mode(self, arg1: bool) -> None:
        ...
    @property
    def exposure_compensation(self) -> float:
        """
        EV compensation while physical_camera is on (+1 doubles brightness).
        """
    @exposure_compensation.setter
    def exposure_compensation(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def focus_distance(self) -> float:
        """
        Focus plane distance in scene units/meters (default 10).
        """
    @focus_distance.setter
    def focus_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def fog_anisotropy(self) -> float:
        ...
    @fog_anisotropy.setter
    def fog_anisotropy(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def fog_march_half_res(self) -> bool:
        """
        Run the sun's fog march at half resolution in a pass of its own (frame_timings fog_march_ms), each pixel blended with its reprojected history (about ten frames, the sky's too), and upsampled by matching each pixel's distance; a pixel with no match (the sky between leaves) marches its own. Ray-traced shadows only. Off by default.
        """
    @fog_march_half_res.setter
    def fog_march_half_res(self, arg1: bool) -> None:
        ...
    @property
    def fog_march_rt_range(self) -> float:
        """
        Metres from the eye the fog march's traced steps cover (0, the default: the whole leg). With a range they sit within it, where the shafts between near trunks are, and 8 untraced steps take the rest of the leg, lit through the shadow maps where they cover it, else unshadowed.
        """
    @fog_march_rt_range.setter
    def fog_march_rt_range(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def fog_march_steps(self) -> int:
        """
        The most shadow-traced steps a pixel takes in the sun's volumetric fog march (the shafts through height fog), one ray each: 1 to 64, default 12. They stand where the haze is, and a pixel with little haze before it takes fewer.
        """
    @fog_march_steps.setter
    def fog_march_steps(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def fog_shadow_opaque_cutouts(self) -> bool:
        """
        The volumetric sun march (shafts, aerial glow) traces a shadow ray at each of its 16 steps. True (the default) makes a fog shadow ray commit on its first hit, so an alpha-tested crown is an opaque blob to the fog: gaps between crowns still make the shafts, surface shadows keep their shapes, and a forest of card trees costs half the frame it did. False alpha-tests every cutout card the ray crosses, as the surface shadows do: exact, for a scene whose cutouts are sparse and large (a chain-link fence, a net, a railing) and would otherwise wall off the fog.
        """
    @fog_shadow_opaque_cutouts.setter
    def fog_shadow_opaque_cutouts(self, arg1: bool) -> None:
        ...
    @property
    def frame_timings(self) -> dict:
        ...
    @property
    def fsr(self) -> bool:
        """
        AMD FSR 3.1 upscaler on/off (no-op / False if unavailable — see fsr_available). Setting True while unavailable prints the reason to stderr once per process.
        """
    @fsr.setter
    def fsr(self, arg1: bool) -> None:
        ...
    @property
    def fsr_available(self) -> bool:
        """
        True when FSR was compiled in and its context created on this GPU.
        """
    @property
    def gbuffer_msaa(self) -> int:
        """
        G-buffer MSAA sample count (1, 2 or 4; default 1 = off). Stabilizes silhouette/edge flicker in the deferred renderer.
        """
    @gbuffer_msaa.setter
    def gbuffer_msaa(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def gpu_instances(self) -> bool:
        """
        The instanced meshes' per-frame work on the GPU: their world matrices, G-buffer draw records (frustum cull included) and ray-tracing instances written by compute instead of the CPU, byte for byte the CPU's. Off by default; a script can A/B it on its own content.
        """
    @gpu_instances.setter
    def gpu_instances(self, arg1: bool) -> None:
        ...
    @property
    def gpu_memory(self) -> dict:
        """
        Device memory the renderer holds through its allocator, in bytes: allocated_bytes (every buffer, image and acceleration structure it created) and reserved_bytes (the memory blocks those live in, slack included). Cheap enough to read every frame.
        """
    @property
    def indirect_opaque_cutouts(self) -> bool:
        """
        The indirect rays and alpha-tested cutouts. False (the default): the GI bounce, the probe sweep and the ambient-occlusion rays pass a cutout's transparent texels inside their traversal, as the shadow ray, the reflections and the path tracer do, up to 8 of them, and pay a material read, a UV fetch and a texture sample per texel passed. True: they take the first cutout they meet as a hit, transparent texel or not, so under a card tree's crown they see a closed roof (no sky, no bounce from the lit leaves above, black occlusion) and a decal or cut-out sign darkens its whole square.
        """
    @indirect_opaque_cutouts.setter
    def indirect_opaque_cutouts(self, arg1: bool) -> None:
        ...
    @property
    def lens_distortion(self) -> dict:
        """
        Current lens distortion as a dict (see set_lens_distortion).
        """
    @property
    def lens_overscan(self) -> float:
        """
        Render the scene with the frustum widened by this factor so the lens warp has real geometry for the output corners instead of a clamped, smeared border. Barrel distortion (k1 < 0) needs it; 1.15-1.3 covers typical wide lenses. Costs effective resolution (the same pixels cover a wider field). camera_intrinsics still reports the OUTPUT camera. Ignored for 'fisheye', whose wider field comes from side views. Default 1 (off).
        """
    @lens_overscan.setter
    def lens_overscan(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lens_softness(self) -> dict:
        """
        Current lens-softness settings as a dict.
        """
    @property
    def lighting_view(self) -> str:
        """
        One lighting term in place of the lit frame: 'final' (default), 'direct_unshadowed' (analytic direct light, no shadows), 'direct_temporal' (times the shadow ratio accumulated over frames, before spatial filtering), 'direct' (times the denoised shadow ratio), 'indirect_temporal' (diffuse bounce light accumulated over frames, before spatial filtering), 'indirect' (denoised), 'reflections' (after the roughness blur), 'final_temporal' (the lit frame before spatial filtering). Tone mapping and TAA still run. Needs denoise on; primary view only.
        """
    @lighting_view.setter
    def lighting_view(self, arg1: str) -> None:
        ...
    @property
    def motion_blur(self) -> float:
        """
        Camera motion blur from per-pixel motion vectors: the shutter's open fraction of the frame interval (0.5 = a 180 degree shutter, 1 = a full frame of smear; up to 4, for an exposure longer than the frame). 0 disables (default).
        """
    @motion_blur.setter
    def motion_blur(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def occlusion_culling(self) -> bool:
        """
        Two-phase GPU occlusion culling: hidden objects stop paying raster cost (phase-2 same-frame recovery, no popping). Works with gbuffer_msaa. Wins scale with occlusion (interiors, city blocks). Default off.
        """
    @occlusion_culling.setter
    def occlusion_culling(self, arg1: bool) -> None:
        ...
    @property
    def orthographic_scene_rendering(self) -> bool:
        """
        Is an OrthographicCamera a 3D view? Default True: a standalone render with one is shaded, depth-tested and backgrounded exactly like a perspective render. False draws it as a 2D overlay instead: unlit fills in scene order, no depth test, a background colour but no background texture. A second ortho render() over an open frame inside canvas.animate is an overlay either way.
        """
    @orthographic_scene_rendering.setter
    def orthographic_scene_rendering(self, arg1: bool) -> None:
        ...
    @property
    def overlay_color_grade(self) -> bool:
        """
        ParticleField sprites composited after the post stack take the white balance and colour grade (set_white_balance, set_color_grade) as the frame does, so a sprite lands where a graded surface colour would instead of flatter and greyer. That is the field glow always, and the billboards on the built-in TAA path and on secondary views. On the DLSS/FSR path the billboards are blended into the scene before the tone map and always graded with it (ungraded over a solid-colour background, like the background itself). Off by default; changes nothing without a white balance or grade.
        """
    @overlay_color_grade.setter
    def overlay_color_grade(self, arg1: bool) -> None:
        ...
    @property
    def overlay_depth_from_gbuffer(self) -> bool:
        """
        The depth the overlay passes (world sprites, overlay-layer and unlit transparent meshes) test against comes from the G-buffer's depth, resampled by one fullscreen triangle, instead of a second rasterization of the whole scene at display resolution (one draw per visible entry: 1.1 ms of CPU and 0.95 ms of GPU a frame on a 265k-instance forest). The resampled depth is at render scale and TAA-jittered, so an overlay drawn on a surface can flicker against it: a scene with lines or wireframe materials keeps the drawn depth regardless. Off by default.
        """
    @overlay_depth_from_gbuffer.setter
    def overlay_depth_from_gbuffer(self, arg1: bool) -> None:
        ...
    @property
    def pass_timings(self) -> list:
        """
        Per-pass GPU times of the last completed frame: a list of (name, view, gpu_ms) tuples in render-graph execution order, every view included (view 0 is the primary, otherwise the add_view handle). A row spans the pass and the barriers before it; rows meet rather than overlap, so their sum is the render graph's span and gpu_total_ms minus that sum is the work outside the graph (HUD passes, sprites, ImGui, present). The first and last rows, graph.entry and graph.exit, are the graph's boundary barriers. Empty when the device has no timestamps.
        """
    @property
    def path_trace_active(self) -> bool:
        ...
    @property
    def path_trace_progress(self) -> float:
        """
        path_trace_samples with the pass in progress counted by its share of the rows: rises with every frame that traces.
        """
    @property
    def path_trace_samples(self) -> int:
        """
        Samples per pixel accumulated over the whole picture so far in the session.
        """
    @property
    def physical_camera(self) -> bool:
        """
        Derive exposure from aperture/shutter/ISO (EV100) instead of tone_mapping_exposure; the HDR target is pre-exposed so 100k-lux daylight survives fp16. Defaults = sunny-16 (f/16, 1/125 s, ISO 100). Pair with physical_light_units. Default off.
        """
    @physical_camera.setter
    def physical_camera(self, arg1: bool) -> None:
        ...
    @property
    def physical_light_units(self) -> bool:
        """
        Interpret light intensities photometrically: directional = lux (sun ~100000), point/spot = lumens, rect/emissive = nits. Default off.
        """
    @physical_light_units.setter
    def physical_light_units(self, arg1: bool) -> None:
        ...
    @property
    def probe_cascades(self) -> int:
        """
        Camera-centred probe cascades for a scene too large for one probe grid (a harbour, a fjord). 0 (default): one grid fitted to the scene's bounds, whatever its size. 1..4: a scene whose fit would space probes more than 2 m apart gets that many windows around the primary camera, 1, 4, 16 and 64 m apart. Every window is updated every frame, so it costs frame time (about 1.7 ms for 3 on an RTX 4060 Laptop). Set it before the first frame. The env var THREEPP_VK_PROBE_CASCADES, when set, takes precedence.
        """
    @probe_cascades.setter
    def probe_cascades(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def probe_gi(self) -> bool:
        """
        Toggle the world-space irradiance probe grid (multi-bounce GI + occlusion-correct ambient). Default ON; needs deferred_ao + denoise on. Interiors read physically dark — pair with auto_exposure or a raised tone_mapping_exposure. False restores the legacy cosmetic ambient.
        """
    @probe_gi.setter
    def probe_gi(self, arg1: bool) -> None:
        ...
    @property
    def ray_tracing(self) -> bool:
        """
        True when the device traces rays (ray query + acceleration structures) and THREEPP_VULKAN_NO_RT=1 did not turn them off. False: a raster-only frame where every ray misses (sky/env-only GI and reflections, no lidar); shadows come from shadow maps (shadow_mode).
        """
    @property
    def render_scale(self) -> float:
        """
        Internal render scale in [0.25, 1.0]: the G-buffer and ray-traced passes run at extent * scale and the temporal upscaler restores full resolution. Default 0.67; 1.0 = none. The AOVs and camera_intrinsics have the scaled size: set 1.0 to pair them pixel for pixel with the picture. Raises ValueError outside the range (supersampling above 1 is not supported).
        """
    @render_scale.setter
    def render_scale(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def restir_di(self) -> bool:
        """
        ReSTIR DI (resampled importance sampling of the emitters at
        primary surfaces, no reuse across frames or pixels) for the
        deferred shade's next-event estimation.
        Default on. Off falls back to the legacy per-light NEE loops:
        cheaper with a handful of lights, markedly noisier with many.
        """
    @restir_di.setter
    def restir_di(self, arg1: bool) -> None:
        ...
    @property
    def rolling_shutter(self) -> dict:
        """
        Current rolling-shutter settings as a dict.
        """
    @property
    def scene_capture(self) -> bool:
        """
        Toggle scene-only swapchain capture (post-TAA, pre-overlay). When on, read it via read_scene_pixels(); off = no cost.
        """
    @scene_capture.setter
    def scene_capture(self, arg1: bool) -> None:
        ...
    @property
    def sensor_noise(self) -> dict:
        """
        Current sensor-noise settings as a dict.
        """
    @property
    def sensor_only_surfaces(self) -> bool:
        """
        Whether sensor-only surfaces are perceivable at all (the scene master switch).
        """
    @property
    def shadow_cache_stale_frames(self) -> int:
        """
        Frames a cached sun cascade may keep a changed static caster set before it is redrawn. 0 (default) redraws at once: a scene whose LODs change as the camera moves redraws its cascades every frame. n > 0: casters that joined are drawn over the cache meanwhile, ones that left keep their old shadow for up to n frames (a mesh that starts moving leaves its shadow behind that long).
        """
    @shadow_cache_stale_frames.setter
    def shadow_cache_stale_frames(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def shadow_cascades(self) -> int:
        """
        The sun's shadow cascades, 1-4 (default 4).
        """
    @shadow_cascades.setter
    def shadow_cascades(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def shadow_distance(self) -> float:
        """
        How far the sun's shadow cascades reach, metres; 0 (default) = the camera's far plane clamped to [50, 2000].
        """
    @shadow_distance.setter
    def shadow_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def shadow_mode(self) -> str:
        """
        How the sun and lamps cast shadows: 'auto' (ray traced where ray_tracing, else shadow maps), 'rt' (a ray per light per pixel), 'sm' (shadow maps: the sun in cascades, the strongest lamps near the camera in their own maps), 'off'.
        """
    @shadow_mode.setter
    def shadow_mode(self, arg1: str) -> None:
        ...
    @property
    def shadow_mode_active(self) -> str:
        """
        The shadow mode that runs: 'rt', 'sm' or 'off' (never 'auto').
        """
    @property
    def shadowed_lamps(self) -> tuple[int, int]:
        """
        (spots, points) as set_shadowed_lamps left them.
        """
    @property
    def sharpen_strength(self) -> float:
        """
        Post-TAA RCAS sharpen strength (default 0.5). 0 disables.
        """
    @sharpen_strength.setter
    def sharpen_strength(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sim_time(self) -> float | None:
        """
        Simulation time in seconds that pins EVERY wall-clock read the frame
        path makes, or None while the renderer runs on the wall clock (the
        default). Pinned, it drives every renderer-side animated field: the
        ocean/DisplacedMesh FFT deform and its foam decay, grass wind, the
        clouds, the shared shader timeSec (water, particle lights, splats),
        the TAA's frame time and the DLSS/FSR frame deltas. Set it once per frame
        BEFORE render(), monotonically non-decreasing; stepping it by a fixed
        dt makes ocean/grass/particle animation deterministic and frame-rate
        independent, and the output replayable bit-for-bit. Unpinned, an
        offline render whose frames take 80 ms of wall time animates the sea
        ~5x faster than the dt the app integrates its own physics with (the
        hull can no longer follow the waves). None returns to
        the wall clock, which is what a live window wants; a negative time
        raises.
        A headless canvas with sim_time never set does not read the wall
        clock: the renderer steps its own clock 1/60 s per frame and says so
        once on stderr, so a stepped loop renders as a 60 fps one. Set
        sim_time for any other rate; the getter stays None meanwhile.
        """
    @sim_time.setter
    def sim_time(self, arg1: typing.SupportsFloat | typing.SupportsIndex | None) -> None:
        ...
    @property
    def splat_depth_aov(self) -> bool:
        """
        Whether the APPLICATION asked for the splat depth AOV. Note the renderer also turns it on by itself — the first frame a scene holds both splat clouds and overlay content (lines, wireframe, world sprites, unlit transparent meshes), so the cloud can occlude them — and that does NOT show up here. A read_gbuffer_aov_raw('splat_depth') can therefore succeed while this is False; it returns None only when the AOV is genuinely unallocated (a 1x1 placeholder).
        """
    @property
    def splat_depth_aov_mode(self) -> str:
        """
        Which statistic set_splat_depth_aov asked for: 'off', 'expected' or 'median'. 'off' with a readable AOV means the renderer latched it on for overlay occlusion, in which case the image carries the median.
        """
    @property
    def starfield(self) -> float:
        """
        Procedural star field drawn on sky pixels. 0 disables (default); ~1.0 is a night sky. Ramp it with the daylight rather than snapping it on.
        """
    @starfield.setter
    def starfield(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def stochastic_tiling_integer_hash(self) -> bool:
        """
        Stochastic tiling of the detail and terrain-band layers: an exact integer hash per lattice vertex. The default float hash can give one vertex two offsets, and the texture then steps along that lattice edge (hard straight lines at 0, 60 and 120 degrees). On removes the lines and redraws every offset, so the texture placement of such a scene changes. Off by default.
        """
    @stochastic_tiling_integer_hash.setter
    def stochastic_tiling_integer_hash(self, arg1: bool) -> None:
        ...
    @property
    def sun_angular_radius(self) -> float:
        """
        Directional-light angular radius in degrees for soft sun shadows (default 0 = hard shadow; the real sun is about 0.27).
        """
    @sun_angular_radius.setter
    def sun_angular_radius(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def sun_soft_distance(self) -> float:
        """
        Metres from the eye past which the soft sun's penumbra is not refined: where its 3 probe rays disagree they return their mean instead of tracing 13 more, and the denoiser smooths it. 0 (the default) refines everywhere.
        """
    @sun_soft_distance.setter
    def sun_soft_distance(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def tlas_stats(self) -> dict:
        """
        Scene build counters since the renderer was made: TLAS full builds and refits, the instance count of the latest one; drift_rebuilds (of the full builds, the ones made because instances had moved so far that the refitted tree cost the rays more than a new one); structural_rebuilds (the entry list re-derived behind a device drain: a skinned, displaced, morphed or tet mesh or a ParticleField added or removed, a mesh changing class), slot_edits (meshes added or removed, a GrassMesh among them, an InstancedMesh count changed, a first show, a geometry, material or texture swap: written into the entry slots in place, no drain) and history_resets (temporal histories wiped: a new environment, a resize, reset_temporal_history; never an object added or removed), environments_filtered (HDR environment textures filtered for the reflections; the previous one is kept, so going back to it does not count unless it was edited meanwhile), records_pruned and textures_pruned (geometries and textures that died, freed by a slot edit without a rebuild), texture_slots_in_use (of 2048), texture_slot_fallbacks (textures that found no slot and drew without their map), sprite_textures and screen_sprite_atlases (images held now for world-space Sprite, ParticleSprites and ParticleField billboard textures, and for screen-space Sprites; each goes when its texture is disposed of), admissions_deferred (meshes that arrived hidden and were admitted over the following frames), admissions_landed (of those, landed while still hidden), swap_edits (a geometry, material or texture swapped on a mesh, taken by a slot edit), slot_pool_growths (slot edits that outgrew the slot pool and grew it in place, no device wait), slot_capacity (the entries the pool holds now, see reserve_entry_slots), flat_checks (frames with nothing added, removed or swapped settled with no walk of the scene graph), versioned_deltas (slot deltas that visited only the subtrees whose structure moved), slot_deltas (slot edits taken edit-proportionally: only the nodes and spans that changed found and placed) and moving_entries (the entries the last frame treated as moving: moved, shown or hidden in the last 30 frames, their shadow, GI and reflection histories kept short; an instance-matrix edit counts only the instances whose matrix changed).
        """
    @property
    def tone_mapping_exposure(self) -> float:
        ...
    @tone_mapping_exposure.setter
    def tone_mapping_exposure(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def triangle_view(self) -> bool:
        """
        Colour every triangle the primary view draws, in place of the materials' albedo (the lighting stays): a virtualized mesh shows the clusters' triangles, any other mesh its own. Off by default.
        """
    @triangle_view.setter
    def triangle_view(self, arg1: bool) -> None:
        ...
    @property
    def underwater_ambient_falloff(self) -> float:
        """
        How fast the sky's light dies with depth under the murk: the environment, AmbientLight and HemisphereLight terms of a submerged point are scaled by exp(-falloff * sigma_t * depth) per channel, and what they lose is made up by the water's own light (murk colour times the ambient light). 1 uses the murk's extinction over the vertical distance to the surface; 0 (default) leaves the ambient terms as they are at any depth.
        """
    @underwater_ambient_falloff.setter
    def underwater_ambient_falloff(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def underwater_murk_extinction(self) -> Vector3:
        """
        The murk's sigma_t per channel (1/m), as last set.
        """
    @property
    def underwater_sprite_foreshortening(self) -> bool:
        """
        ParticleField billboards under the murk, seen from a camera in the air, scaled by the solid angle refraction leaves them (about cos i / cos t, on top of the Fresnel loss at the crossing): motes just under the surface fade out toward the horizon instead of sparkling on the water. True by default; False draws them at the full light of their path length.
        """
    @underwater_sprite_foreshortening.setter
    def underwater_sprite_foreshortening(self, arg1: bool) -> None:
        ...
    @property
    def unlit_fog_scatter(self) -> bool:
        """
        Volumetric in-scatter on unlit surfaces (MeshBasicMaterial). Off by default: an unlit pixel gets the fog's extinction and ambient scatter only, so a basic-material tree behind sunlit haze reads as a cut-out. True adds the cloud layer, point-light glow, spot beams and sun shafts in front of it, as lit surfaces get them.
        """
    @unlit_fog_scatter.setter
    def unlit_fog_scatter(self, arg1: bool) -> None:
        ...
    @property
    def vignetting(self) -> dict:
        """
        Current vignetting settings as a dict.
        """
    @property
    def virtualized_cache_dir(self) -> str:
        """
        Where finished cluster hierarchies are kept between runs: one file per content hash, builder version and parameters, so a scene that comes back finds its hierarchies in milliseconds instead of building them. The user cache dir by default (THREEPP_VULKAN_CLUSTER_CACHE=<dir> moves it, =0 turns it off); '' turns it off. Applies to hierarchies started afterwards.
        """
    @virtualized_cache_dir.setter
    def virtualized_cache_dir(self, arg1: str) -> None:
        ...
    @property
    def virtualized_cache_limit_mb(self) -> int:
        """
        The most the cluster cache directory keeps, in megabytes (default 4096; 0 = no limit): when a hierarchy is written, and when the directory is first used, the oldest files are deleted until the rest fit (a file that is read counts as new). THREEPP_VULKAN_CLUSTER_CACHE_MB sets the starting value.
        """
    @virtualized_cache_limit_mb.setter
    def virtualized_cache_limit_mb(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def virtualized_error_px(self) -> float:
        """
        The error a virtualized mesh's drawn cluster may show, in pixels (default 1). 0 draws level 0 only: the triangles of the mesh itself, in cluster order.
        """
    @virtualized_error_px.setter
    def virtualized_error_px(self, arg1: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def virtualized_geometry(self) -> bool:
        """
        Static opaque meshes (and instanced meshes) with enough triangles are cut into clusters with a hierarchy of simplified levels, built on worker threads, and the primary view draws only the clusters in its frustum, at the level whose error is at most virtualized_error_px: the triangles drawn follow the pixels, not the triangles in the scene. Until a mesh's hierarchy is built it draws the ordinary way. Secondary views, sensors, shadow maps and all rays keep the full-resolution mesh. Works with occlusion_culling and overlays; not with gpu_instances (virtualized_stats counts the frames drawn the ordinary way). On by default; False draws every mesh from its own triangles.
        """
    @virtualized_geometry.setter
    def virtualized_geometry(self, arg1: bool) -> None:
        ...
    @property
    def virtualized_min_triangles(self) -> int:
        """
        A mesh is virtualized when its triangles times its instances reach this number (default 20000) and it has at least 256 triangles.
        """
    @virtualized_min_triangles.setter
    def virtualized_min_triangles(self, arg1: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def virtualized_stats(self) -> dict:
        """
        What virtualized geometry did: hierarchies built (cache_hits of them from the disk cache) / in flight / failed, runs of instances drawn from clusters, the memory the landed hierarchies hold now (hierarchy_bytes: one that was dropped or freed is not counted) and that of the pass's lists, and last frame's measurement (clusters kept, clusters left out because other things hide them, triangles drawn, (instance, cluster) pairs tested; one frame behind), list_overflows (frames the lists ran out), ceiling_fallbacks (frames whose cluster work passed what the cull addresses, 2^32 pairs or 2^22 runs, and were drawn the ordinary way) and standard_frames (frames with hierarchies ready that drew the ordinary way all the same: gpu_instances, the frames after a ceiling fallback).
        """
class Warehouse(Group):
    """
    A pallet warehouse laid out from its size, its trucks and its docks: a FactoryHall with racking on both sides of every aisle, places for goods by the docks, docks with levellers over a yard, ways for people, doors and stairs. The aisles run along z, from the docks at -z. The origin is on the floor in the middle of the hall, and the ground round it lies at ground_level. Its lamps light it like a FactoryHall's. The same params give the same warehouse.
    """
    def __init__(self, params: WarehouseParams = ...) -> None:
        ...
    def colliders(self) -> list[ColliderBox]:
        """
        ColliderBoxes for all that does not move: hall, racks, barriers, levellers, stairs, ramp and yard. PhysxWorld.add_warehouse makes bodies of these and of the pallets.
        """
    def create_lights(self, direct: bool = True) -> Group:
        """
        As FactoryHall.create_lights.
        """
    def find(self, code: str) -> WarehouseLocation | None:
        """
        The place with this code on its label, or None.
        """
    def route(self, from_: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], to: tuple[typing.SupportsFloat | typing.SupportsIndex, typing.SupportsFloat | typing.SupportsIndex], on_foot: bool = False) -> list[tuple[float, float]]:
        """
        The shortest way along the lanes, corner by corner as (x, z), from the place on them nearest to from_ to the one nearest to `to`. On foot it may go along every lane, else not along those for people.
        """
    def set_daylight(self, radiance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    def set_lamp_intensity(self, radiance: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def aisle_width(self) -> float:
        """
        From goods to goods.
        """
    @property
    def aisles(self) -> int:
        ...
    @property
    def docks(self) -> list[WarehouseDock]:
        ...
    @property
    def exits(self) -> list[tuple[float, float]]:
        """
        Middles of the doors out, on the floor inside them, as (x, z).
        """
    @property
    def farthest_from_exit(self) -> float:
        """
        From the place on the lanes that is farthest from a way out.
        """
    @property
    def ground_level(self) -> float:
        ...
    @property
    def hall(self) -> FactoryHall:
        ...
    @property
    def lanes(self) -> list[WarehouseLane]:
        """
        The map of the ways, between two of `nodes` each.
        """
    @property
    def locations(self) -> list[WarehouseLocation]:
        """
        All places in the racks, by their codes.
        """
    @property
    def nodes(self) -> list[tuple[float, float]]:
        """
        Where the lanes meet and end, as (x, z).
        """
    @property
    def params(self) -> WarehouseParams:
        """
        A copy, as built: a warehouse does not change but for its light.
        """
    @property
    def racks(self) -> PalletRack:
        """
        All of them, as one PalletRack.
        """
    @property
    def staged(self) -> list[WarehouseStaged]:
        """
        The places for goods by the docks.
        """
class WarehouseDock:
    @property
    def height(self) -> float:
        ...
    @property
    def number(self) -> int:
        """
        From 1, from -x.
        """
    @property
    def stand(self) -> tuple[float, float]:
        """
        The (x, z) on the floor behind its leveller.
        """
    @property
    def width(self) -> float:
        """
        Of its gate.
        """
    @property
    def x(self) -> float:
        """
        Its middle.
        """
class WarehouseLane:
    """
    A straight lane between two of Warehouse.nodes. Nothing stands in it over its whole width, but for a gate that is not open in the one for driving in.
    """
    def __repr__(self) -> str:
        ...
    @property
    def from_(self) -> int:
        ...
    @property
    def to(self) -> int:
        ...
    @property
    def way(self) -> WarehouseWay:
        ...
    @property
    def width(self) -> float:
        ...
class WarehouseLocation:
    """
    A place for a pallet in the racks of a Warehouse.
    """
    def __repr__(self) -> str:
        ...
    @property
    def aisle(self) -> int:
        """
        From 1, from -x.
        """
    @property
    def bay(self) -> int:
        """
        From 1, from the docks: odd ones on the aisle's -x side, even ones on the other.
        """
    @property
    def code(self) -> str:
        """
        As on its label: aisle, bay, level and place, "03-12-2-1".
        """
    @property
    def column(self) -> int:
        """
        From 1, from the docks.
        """
    @property
    def heading(self) -> float:
        """
        About y, of one who stands there with +z ahead and faces it.
        """
    @property
    def level(self) -> int:
        """
        0 is the floor.
        """
    @property
    def place(self) -> int:
        """
        Its index in Warehouse.racks.places.
        """
    @property
    def position(self) -> Vector3:
        """
        Under the middle of the pallet.
        """
    @property
    def stand(self) -> tuple[float, float]:
        """
        The (x, z) on the floor in the middle of the aisle before it.
        """
class WarehouseParams:
    """
    Lengths in metres.
    """
    beam_color: Color
    guard_color: Color
    outside_color: Color
    steel_color: Color
    truck: WarehouseTruck
    upright_color: Color
    wall_color: Color
    def __init__(self) -> None:
        ...
    @property
    def clear_height(self) -> float:
        """
        Floor to the underside of the trusses.
        """
    @clear_height.setter
    def clear_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def daylight(self) -> float:
        """
        Radiance of the rooflights.
        """
    @daylight.setter
    def daylight(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def dock_height(self) -> float:
        """
        Of the floor over the yard.
        """
    @dock_height.setter
    def dock_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def dock_open(self) -> float:
        """
        Of the docks' gates: 0 shut, 1 all the way up.
        """
    @dock_open.setter
    def dock_open(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def docks(self) -> int:
        ...
    @docks.setter
    def docks(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def drive_in(self) -> bool:
        """
        A gate with a ramp up to it, at the end of the lane behind the docks.
        """
    @drive_in.setter
    def drive_in(self, arg0: bool) -> None:
        ...
    @property
    def fill(self) -> float:
        """
        Share of the racks' places that hold a pallet.
        """
    @fill.setter
    def fill(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def lamp_intensity(self) -> float:
        """
        Radiance of the lamps.
        """
    @lamp_intensity.setter
    def lamp_intensity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def length(self) -> float:
        """
        Inside the walls, along the docks. It becomes a whole number of aisles.
        """
    @length.setter
    def length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def level_height(self) -> float:
        """
        From beam to beam.
        """
    @level_height.setter
    def level_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def levels(self) -> int:
        """
        Pairs of beams above each other, 0 for as many as there is height for.
        """
    @levels.setter
    def levels(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def seed(self) -> int:
        ...
    @seed.setter
    def seed(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def staging(self) -> float:
        """
        Depth of the floor for goods by the docks, at least.
        """
    @staging.setter
    def staging(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def staging_fill(self) -> float:
        """
        The same of the places on the floor by the docks.
        """
    @staging_fill.setter
    def staging_fill(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def width(self) -> float:
        """
        Inside the walls. What it has over a whole number of bays goes to the goods by the docks.
        """
    @width.setter
    def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def yard(self) -> float:
        """
        Depth of the paving before the docks, 0 for none.
        """
    @yard.setter
    def yard(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class WarehouseStaged:
    """
    A place for goods on the floor by the docks of a Warehouse.
    """
    @property
    def colliders(self) -> list[ColliderBox]:
        """
        In the frame of position and yaw.
        """
    @property
    def dock(self) -> int:
        """
        The number of the one it is beside.
        """
    @property
    def load(self) -> LoadKind:
        ...
    @property
    def occupied(self) -> bool:
        ...
    @property
    def position(self) -> Vector3:
        """
        Under the middle of the pallet.
        """
    @property
    def yaw(self) -> float:
        ...
class WarehouseTruck:
    """
    What works in the aisles of a Warehouse, which says how wide they are.
    
    Members:
    
      Counterbalance : 3.8 m.
    
      Reach : 2.9 m.
    
      Turret : 1.8 m: turns its forks and not itself.
    """
    Counterbalance: typing.ClassVar[WarehouseTruck]  # value = <WarehouseTruck.Counterbalance: 0>
    Reach: typing.ClassVar[WarehouseTruck]  # value = <WarehouseTruck.Reach: 1>
    Turret: typing.ClassVar[WarehouseTruck]  # value = <WarehouseTruck.Turret: 2>
    __members__: typing.ClassVar[dict[str, WarehouseTruck]]  # value = {'Counterbalance': <WarehouseTruck.Counterbalance: 0>, 'Reach': <WarehouseTruck.Reach: 1>, 'Turret': <WarehouseTruck.Turret: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class WarehouseWay:
    """
    What a lane of a Warehouse is for.
    
    Members:
    
      Aisle : Between two rows of racks.
    
      Cross : Across the aisles, with traffic both ways.
    
      Dock : From the lane behind the docks onto a leveller.
    
      DriveIn : Out through the gate to the top of the ramp: free when dock_open is 1.
    
      Foot : For people.
    """
    Aisle: typing.ClassVar[WarehouseWay]  # value = <WarehouseWay.Aisle: 0>
    Cross: typing.ClassVar[WarehouseWay]  # value = <WarehouseWay.Cross: 1>
    Dock: typing.ClassVar[WarehouseWay]  # value = <WarehouseWay.Dock: 2>
    DriveIn: typing.ClassVar[WarehouseWay]  # value = <WarehouseWay.DriveIn: 3>
    Foot: typing.ClassVar[WarehouseWay]  # value = <WarehouseWay.Foot: 4>
    __members__: typing.ClassVar[dict[str, WarehouseWay]]  # value = {'Aisle': <WarehouseWay.Aisle: 0>, 'Cross': <WarehouseWay.Cross: 1>, 'Dock': <WarehouseWay.Dock: 2>, 'DriveIn': <WarehouseWay.DriveIn: 3>, 'Foot': <WarehouseWay.Foot: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class WaterProperties:
    """
    Iso-velocity water: Mackenzie (1981) sound speed, Francois & Garrison (1982) absorption.
    """
    def __init__(self) -> None:
        ...
    def absorption_db_per_km(self, frequency_hz: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def sound_speed(self) -> float:
        """
        m/s
        """
    @property
    def depth(self) -> float:
        """
        m
        """
    @depth.setter
    def depth(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def ph(self) -> float:
        ...
    @ph.setter
    def ph(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def salinity(self) -> float:
        """
        PSU
        """
    @salinity.setter
    def salinity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def temperature(self) -> float:
        """
        deg C
        """
    @temperature.setter
    def temperature(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class Weather:
    """
    The weather of a scene in physical units, a pure function of scenario time: one object shared by everything that derives an effect from it. Ocean.set_weather(w) takes its wind, fetch and swell; MarineRadar.weather = w makes the radar read its sea state and rain.
    """
    def __init__(self) -> None:
        ...
    def rain_rate_at(self, x: typing.SupportsFloat | typing.SupportsIndex, z: typing.SupportsFloat | typing.SupportsIndex, time: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        Rain rate (mm/h) at the surface point (x, z) at `time`: the cells' sum.
        """
    def significant_wave_height(self) -> float:
        """
        Significant wave height (m) of the sea this wind, fetch and swell raise: the analytic height of the ocean's spectrum.
        """
    @property
    def fetch(self) -> float:
        """
        m of open water upwind; 0 = a fully developed sea.
        """
    @fetch.setter
    def fetch(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def rain(self) -> list[RainCell]:
        """
        List of RainCell (a copy: assign a new list to change it).
        """
    @rain.setter
    def rain(self, arg1: collections.abc.Sequence[RainCell]) -> None:
        ...
    @property
    def swell_height(self) -> float:
        """
        Significant height of the swell, m.
        """
    @swell_height.setter
    def swell_height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def swell_period(self) -> float:
        """
        s
        """
    @swell_period.setter
    def swell_period(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def swell_theta(self) -> float:
        """
        Direction the swell travels toward, radians.
        """
    @swell_theta.setter
    def swell_theta(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wind_speed(self) -> float:
        """
        Wind at 10 m, m/s.
        """
    @wind_speed.setter
    def wind_speed(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def wind_theta(self) -> float:
        """
        Direction the wind blows TOWARD (radians, (cos, sin) in world XZ), as Ocean.
        """
    @wind_theta.setter
    def wind_theta(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
class WildPlant:
    """
    Members:
    
      Heather : Ling in bloom: a dome of sprigs, 0.3 m.
    
      Fireweed : Tall leafy stems under magenta spikes, to 1.4 m.
    
      Moss : A cushion of small shoots, a few centimetres.
    
      Bracken : Arching fronds, to 1 m.
    
      Nettle : Upright stems with pairs of toothed leaves, to 1 m.
    
      CowParsley : White umbels over ferny leaves, to 1.1 m.
    
      MeadowGrass : Tall grass in ear, to 0.9 m.
    
      HairGrass : Fine tufts under open panicles, 0.5 m.
    
      CottonGrass : White fluff on thin stems, 0.45 m.
    
      SedgeTussock : A dense mound of arching blades, green over straw.
    
      Buttercup
    
      Daisy : The oxeye daisy, 0.45 m.
    
      Clover : Red clover, 0.2 m.
    
      Cranesbill : The wood cranesbill, 0.45 m.
    
      Grass : Plain grass: a patch of turf half a metre wide, 0.2 m.
    
      Bilberry : A low bush of oval leaves, blue berries under them, 0.35 m.
    
      WoodFern : The lady fern: a shuttlecock of finely cut fronds, 0.7 m.
    
      WoodSorrel : A carpet of heart-shaped leaves in threes, 0.08 m.
    
      FeatherMoss : A piece of the ragged carpet under spruces, 0.04 m: its shoots run into the next piece's.
    """
    Bilberry: typing.ClassVar[WildPlant]  # value = <WildPlant.Bilberry: 15>
    Bracken: typing.ClassVar[WildPlant]  # value = <WildPlant.Bracken: 3>
    Buttercup: typing.ClassVar[WildPlant]  # value = <WildPlant.Buttercup: 10>
    Clover: typing.ClassVar[WildPlant]  # value = <WildPlant.Clover: 12>
    CottonGrass: typing.ClassVar[WildPlant]  # value = <WildPlant.CottonGrass: 8>
    CowParsley: typing.ClassVar[WildPlant]  # value = <WildPlant.CowParsley: 5>
    Cranesbill: typing.ClassVar[WildPlant]  # value = <WildPlant.Cranesbill: 13>
    Daisy: typing.ClassVar[WildPlant]  # value = <WildPlant.Daisy: 11>
    FeatherMoss: typing.ClassVar[WildPlant]  # value = <WildPlant.FeatherMoss: 18>
    Fireweed: typing.ClassVar[WildPlant]  # value = <WildPlant.Fireweed: 1>
    Grass: typing.ClassVar[WildPlant]  # value = <WildPlant.Grass: 14>
    HairGrass: typing.ClassVar[WildPlant]  # value = <WildPlant.HairGrass: 7>
    Heather: typing.ClassVar[WildPlant]  # value = <WildPlant.Heather: 0>
    MeadowGrass: typing.ClassVar[WildPlant]  # value = <WildPlant.MeadowGrass: 6>
    Moss: typing.ClassVar[WildPlant]  # value = <WildPlant.Moss: 2>
    Nettle: typing.ClassVar[WildPlant]  # value = <WildPlant.Nettle: 4>
    SedgeTussock: typing.ClassVar[WildPlant]  # value = <WildPlant.SedgeTussock: 9>
    WoodFern: typing.ClassVar[WildPlant]  # value = <WildPlant.WoodFern: 16>
    WoodSorrel: typing.ClassVar[WildPlant]  # value = <WildPlant.WoodSorrel: 17>
    __members__: typing.ClassVar[dict[str, WildPlant]]  # value = {'Heather': <WildPlant.Heather: 0>, 'Fireweed': <WildPlant.Fireweed: 1>, 'Moss': <WildPlant.Moss: 2>, 'Bracken': <WildPlant.Bracken: 3>, 'Nettle': <WildPlant.Nettle: 4>, 'CowParsley': <WildPlant.CowParsley: 5>, 'MeadowGrass': <WildPlant.MeadowGrass: 6>, 'HairGrass': <WildPlant.HairGrass: 7>, 'CottonGrass': <WildPlant.CottonGrass: 8>, 'SedgeTussock': <WildPlant.SedgeTussock: 9>, 'Buttercup': <WildPlant.Buttercup: 10>, 'Daisy': <WildPlant.Daisy: 11>, 'Clover': <WildPlant.Clover: 12>, 'Cranesbill': <WildPlant.Cranesbill: 13>, 'Grass': <WildPlant.Grass: 14>, 'Bilberry': <WildPlant.Bilberry: 15>, 'WoodFern': <WildPlant.WoodFern: 16>, 'WoodSorrel': <WildPlant.WoodSorrel: 17>, 'FeatherMoss': <WildPlant.FeatherMoss: 18>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class Windscreen(Mesh):
    """
    A car's windscreen seen from the seat: the glass, the rain on it and the wipers. VulkanRenderer draws the pane after the temporal filter as a tint and each drop as a small water lens over the finished picture (nothing behind the glass is traced, so the view out stays as clean as with no glass); GLRenderer draws the pane only. The rain is simulated: call step(dt, velocity) every frame before render(). Pane frame: +x right from the seat, +y up the glass, +z toward the seat; place() puts it on the car's glass.
    """
    class Rain:
        def __init__(self) -> None:
            ...
        @property
        def drip(self) -> float:
            """
            Canopy drip, mm/h: rain that reaches the road as drops shed from the branches overhead, far larger than raindrops. 0 in the open.
            """
        @drip.setter
        def drip(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drip_size(self) -> float:
            """
            The drips' median diameter, mm.
            """
        @drip_size.setter
        def drip_size(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def rate(self) -> float:
            """
            mm/h at the ground: 1 drizzle, 4 moderate, 10+ heavy; 0 = dry.
            """
        @rate.setter
        def rate(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def smallest(self) -> float:
            """
            mm: lighter drops are not simulated.
            """
        @smallest.setter
        def smallest(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def wind(self) -> Vector3:
            """
            World m/s the rain drifts with.
            """
        @wind.setter
        def wind(self, arg0: Vector3) -> None:
            ...
    class Shape:
        """
        The glass's outline and curvature, metres.
        """
        def __init__(self) -> None:
            ...
        @property
        def bend_radius(self) -> float:
            """
            Across the glass; 0 = flat.
            """
        @bend_radius.setter
        def bend_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def bend_radius_y(self) -> float:
            """
            Along the glass; 0 = flat.
            """
        @bend_radius_y.setter
        def bend_radius_y(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def corner_radius(self) -> float:
            ...
        @corner_radius.setter
        def corner_radius(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def height(self) -> float:
            """
            Bottom edge to top edge, along the glass.
            """
        @height.setter
        def height(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def top_width(self) -> float:
            """
            The top edge.
            """
        @top_width.setter
        def top_width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def width(self) -> float:
            """
            The bottom edge.
            """
        @width.setter
        def width(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Surface:
        def __init__(self) -> None:
            ...
        @property
        def airflow(self) -> float:
            """
            Share of the car's speed the air keeps at the glass.
            """
        @airflow.setter
        def airflow(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def contact_angle(self) -> float:
            """
            Degrees a resting drop meets the glass at: clean ~30, road film 60-80, rain repellent 100+.
            """
        @contact_angle.setter
        def contact_angle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def humidity(self) -> float:
            """
            How slowly the glass dries.
            """
        @humidity.setter
        def humidity(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def hysteresis(self) -> float:
            """
            cos(receding) - cos(advancing): how hard the glass pins a drop.
            """
        @hysteresis.setter
        def hysteresis(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    class Wiper:
        """
        An arm turning about `pivot` (pane-local metres); the blade is its outer blade_length. Angles in radians, 0 along +x, CCW positive.
        """
        on: bool
        pivot: Vector2
        def __init__(self) -> None:
            ...
        @property
        def blade_length(self) -> float:
            ...
        @blade_length.setter
        def blade_length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def drawn(self) -> bool:
            """
            Build a blade and arm mesh (False for a car model that animates its own from wiper_angle()).
            """
        @drawn.setter
        def drawn(self, arg0: bool) -> None:
            ...
        @property
        def length(self) -> float:
            ...
        @length.setter
        def length(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def park_angle(self) -> float:
            ...
        @park_angle.setter
        def park_angle(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def pause(self) -> float:
            """
            Seconds parked between strokes.
            """
        @pause.setter
        def pause(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def period(self) -> float:
            """
            Seconds per stroke out and back.
            """
        @period.setter
        def period(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
        @property
        def sweep(self) -> float:
            """
            Negative = clockwise.
            """
        @sweep.setter
        def sweep(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
            ...
    rain: Windscreen.Rain
    surface: Windscreen.Surface
    def __init__(self, shape: Windscreen.Shape = ...) -> None:
        ...
    def clear(self) -> None:
        """
        Dry glass, wipers parked.
        """
    def film_depth(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        The depth of the film of water at (x, y), metres.
        """
    def outline(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> float:
        """
        Signed distance to the outline, metres (negative inside).
        """
    def place(self, bottom_centre: Vector3, top_centre: Vector3, right: Vector3) -> None:
        """
        Put the pane's frame on the car's glass: the middle of its bottom edge, the middle of its top edge and the car's right, in the coordinates of the object it is added to.
        """
    def set_seed(self, seed: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def splash(self, centre: Vector2, size: Vector2, velocity: Vector2, litres: typing.SupportsFloat | typing.SupportsIndex, seconds: typing.SupportsFloat | typing.SupportsIndex = 0.20000000298023224) -> None:
        """
        Water thrown at the glass: `litres` land within `seconds` over an ellipse of half axes `size` round `centre` and run on along the glass at about `velocity` (pane-local metres and m/s). It lies as a film the air drives and the wipers plough, and breaks up into drops.
        """
    def step(self, dt: typing.SupportsFloat | typing.SupportsIndex, velocity: Vector3) -> None:
        """
        Advance the water and wipers by dt seconds; velocity = the glass's world velocity (the car's), m/s. Call after the car is moved for the frame. Several panes can be stepped at once, a thread to each.
        """
    def surface_z(self, x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex) -> float:
        ...
    def wiper_angle(self, i: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    @property
    def cabin(self) -> Color:
        """
        What a drop's rim shows past the critical angle (a picture value).
        """
    @cabin.setter
    def cabin(self, arg0: Color) -> None:
        ...
    @property
    def drop_blur(self) -> float:
        """
        Extra blur on what drops show, mip levels.
        """
    @drop_blur.setter
    def drop_blur(self, arg0: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
    @property
    def drop_count(self) -> int:
        ...
    @property
    def drops(self) -> numpy.typing.NDArray[numpy.float32]:
        """
        (N, 8) float32: x, y, radius, elongation, dir_x, dir_y, speed, age (metres, m/s, s).
        """
    @property
    def max_drops(self) -> int:
        ...
    @max_drops.setter
    def max_drops(self, arg0: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def shape(self) -> Windscreen.Shape:
        """
        Assign a whole Shape to change it (rebuilds the glass and the wipers).
        """
    @shape.setter
    def shape(self, arg1: Windscreen.Shape) -> None:
        ...
    @property
    def tint(self) -> Color:
        """
        What the glass lets through (a factor on the picture).
        """
    @tint.setter
    def tint(self, arg0: Color) -> None:
        ...
    @property
    def water(self) -> float:
        """
        Litres on the glass.
        """
    @property
    def wipers(self) -> list[Windscreen.Wiper]:
        """
        A copy: change it and assign it back.
        """
    @wipers.setter
    def wipers(self, arg1: collections.abc.Sequence[Windscreen.Wiper]) -> None:
        ...
class WrenchSample:
    """
    One six-component wrench reading, in the measured joint's child frame. force is N, torque is N*m.
    """
    def __repr__(self) -> str:
        ...
    @property
    def force(self) -> Vector3:
        ...
    @property
    def t(self) -> float:
        ...
    @property
    def torque(self) -> Vector3:
        ...
def _ground_cover_fades(pos: numpy.typing.NDArray[numpy.float32], item: numpy.typing.NDArray[numpy.int64], shown: numpy.typing.NDArray[numpy.uint8], first: numpy.typing.NDArray[numpy.int64], lines: numpy.typing.NDArray[numpy.float32], points: numpy.typing.NDArray[numpy.float32], steps: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.int64]:
    """
    GroundCover's: sets what each row shows and returns the rows that changed.
    """
def apply_terrain_preset(preset: typing.SupportsInt | typing.SupportsIndex, params: TerrainParams) -> None:
    """
    Apply named preset: 0=Alpine, 1=Rolling Hills, 2=Desert Mesa, 3=Volcanic.
    """
def apply_tree_preset(preset: typing.SupportsInt | typing.SupportsIndex, params: TreeParams) -> None:
    """
    Apply species preset: 0=Oak, 1=Norway spruce, 2=Silver birch, 3=Weeping willow, 4=Scots pine, and two bushes: 5=Hazel, 6=Grey willow.
    """
def bake_surface(renderer: typing.Any, cloud: SplatCloud, voxel_size: typing.SupportsFloat | typing.SupportsIndex = 0.0, truncation: typing.SupportsFloat | typing.SupportsIndex = 0.0, truncation_voxels: typing.SupportsFloat | typing.SupportsIndex = 4.0, max_weight: typing.SupportsFloat | typing.SupportsIndex = 32.0, weight_floor: typing.SupportsFloat | typing.SupportsIndex = 2.0, max_depth: typing.SupportsFloat | typing.SupportsIndex = 0.0, carve_fast_paths: bool = True, max_block_bytes: typing.SupportsInt | typing.SupportsIndex = 1073741824, pose_set: SplatPoseSet = SplatPoseSet.Orbit, poses: collections.abc.Sequence[BakePose] = [], pose_count: typing.SupportsInt | typing.SupportsIndex = 26, pose_distance: typing.SupportsFloat | typing.SupportsIndex = 0.0, min_component_voxels: typing.SupportsInt | typing.SupportsIndex = 256, fringe_erode: typing.SupportsInt | typing.SupportsIndex = 1, outlier_tolerance: typing.SupportsFloat | typing.SupportsIndex = 1.0) -> SurfaceMesh:
    """
    Fuse a Gaussian-splat cloud into a triangle SurfaceMesh, by rendering it from a set of poses and integrating the median-depth AOV into a TSDF. VULKAN ONLY. Deterministic: the same cloud baked twice gives the same vertices and indices, bit for bit.
    
    Bake AFTER the cloud has its final transform — the vertices come out in WORLD space, so a later rotation of the cloud does not move them.
    
    The knobs that matter first:
      pose_set    Orbit (default) stands OUTSIDE looking in; Interior stands inside looking out. A canyon, a room, anything the camera is IN needs Interior — Orbit reconstructs the outside of its walls instead.
      poses       an explicit list of BakePose overrides pose_set entirely; the answer for replaying a real capture trajectory.
      voxel_size  0 derives it from the cloud's robust fit (radius / 256, clamped to 5 mm .. 10 cm).
      weight_floor is COUNTED IN POSES: 2 means two viewpoints had to agree. It can never be met by fewer poses than its own value.
      min_component_voxels drops islands smaller than this many surface CELLS (voxel_size^2 each) — photogrammetry floaters that survived carving.
    
    An empty result is diagnosed from .stats: see its docstring.
    """
def capture_log(enabled: bool = True, echo: bool = False) -> None:
    """
    Queue log messages for take_log() instead of writing them to stderr; `echo` keeps the stderr line as well. capture_log(False) restores the stderr output. Records already queued stay until taken.
    """
def clamp(value: typing.SupportsFloat | typing.SupportsIndex, low: typing.SupportsFloat | typing.SupportsIndex, high: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def create_pallet(kind: LoadKind = LoadKind.Cartons, max_height: typing.SupportsFloat | typing.SupportsIndex = 1.2000000476837158, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> Group:
    """
    A pallet with its goods, a Group of the meshes 'pallet' and 'load'. max_height is that of the goods.
    """
@typing.overload
def create_rock(rock: Rock) -> LOD:
    """
    The levels of a Rock under a LOD node, casting and receiving shadows.
    """
@typing.overload
def create_rock(params: RockParams = ...) -> LOD:
    ...
def damp(x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, lambda_: typing.SupportsFloat | typing.SupportsIndex, dt: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def data_texture(data: typing.Any, srgb: bool = True) -> Texture:
    """
    Build a Texture from a (height, width, 3|4) uint8 numpy array. srgb=True for colour maps (map, emissive_map); srgb=False for data maps (roughness_map, metalness_map, ao_map). Raises ValueError for pixels that are not whole numbers from 0 to 255, a float image among them.
    """
def deg_to_rad(degrees: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def douglas_wave_height(sea_state: typing.SupportsFloat | typing.SupportsIndex) -> float:
    """
    Mid-band significant wave height (m) of a Douglas sea state.
    """
def egl_available() -> bool:
    """
    True when a display-less hardware GL context can be made here: libEGL loaded and at least one device reported. Use it to choose between EglContext and a Canvas.
    """
def euclidean_modulo(n: typing.SupportsFloat | typing.SupportsIndex, m: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def float_texture(data: typing.Annotated[numpy.typing.ArrayLike, numpy.float32]) -> Texture:
    """
    Build a float (HDR) Texture from a (height, width, 3|4) float32 numpy array: RGBA, linear, equirectangular. This is the sky/IBL texture type — assign it to scene.environment and scene.background. Row 0 is the NADIR (elevation -90 deg) and the last row the zenith, so row i sits at elevation ((i + 0.5) / height - 0.5) * 180 deg; column 0 is u = 0. This is the reverse of a Radiance .hdr file, whose first row is the zenith: an array read from one (demo_common.read_radiance_hdr) needs [::-1] before it comes here. Use Texture.update_float to re-bake one in place.
    """
def foliage_alpha_test(params: TreeParams) -> float:
    ...
def follow_slope(place: Matrix4, rise_x: typing.SupportsFloat | typing.SupportsIndex, rise_z: typing.SupportsFloat | typing.SupportsIndex, most: typing.SupportsFloat | typing.SupportsIndex = 0.44999998807907104) -> Matrix4:
    """
    A tree's placement matrix laid on ground that rises by rise_x and rise_z for each metre along x and z: the trunk stays upright, and the roots follow the hill. A slope steeper than most is followed only that far.
    """
def generate_uuid() -> str:
    ...
def icp_point_to_point(source: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], target: VoxelGrid, pose: Matrix4, opts: IcpOptions = ...) -> IcpResult:
    """
    Register source (N,3) float32 array against a VoxelGrid target. pose (Matrix4) is updated in place; seed it with an initial guess first.
    """
def inverse_lerp(x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, value: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def is_power_of_two(value: typing.SupportsInt | typing.SupportsIndex) -> bool:
    ...
def iso_mesh_to_geometry(iso_mesh: IsoMesh) -> BufferGeometry:
    """
    Convert an IsoMesh to a BufferGeometry ready for tp.Mesh(geom, material).
    """
def lerp(x: typing.SupportsFloat | typing.SupportsIndex, y: typing.SupportsFloat | typing.SupportsIndex, t: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def make_bark_textures(size: typing.SupportsInt | typing.SupportsIndex = 512, seed: typing.SupportsInt | typing.SupportsIndex = 1337, base_color: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [0.3400000035762787, 0.23999999463558197, 0.1599999964237213], style: BarkStyle = BarkStyle.Furrowed) -> tuple:
    """
    Returns (albedo, normal) tiling bark Textures. `style` selects furrowed (oak), plated (conifer) or papery-with-lenticels (birch).
    """
def make_flower_texture(size: typing.SupportsInt | typing.SupportsIndex = 128, seed: typing.SupportsInt | typing.SupportsIndex = 1337) -> Texture:
    """
    RGBA wildflower alpha-cutout Texture. seed % 5 selects petal colour.
    """
def make_foliage_texture(params: TreeParams, size: typing.SupportsInt | typing.SupportsIndex = 256) -> Texture:
    """
    The leaf map that matches params.leaf_style, shape, colour and atlas cells. Use it with mat.alpha_test = foliage_alpha_test(params). None for LeafStyle.Needle, whose needles are geometry with their colour in the vertices.
    """
def make_leaf_texture(size: typing.SupportsInt | typing.SupportsIndex = 256, seed: typing.SupportsInt | typing.SupportsIndex = 1337, base_color: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [0.25999999046325684, 0.44999998807907104, 0.14000000059604645], shape: LeafShape = LeafShape.Ovate, leaflets_per_twig: typing.SupportsInt | typing.SupportsIndex = 8, variants: typing.SupportsInt | typing.SupportsIndex = 2) -> Texture:
    """
    RGBA leaf-sprig alpha-cutout DataTexture: a branchlet of small leaflets with the given blade outline. `variants` is the atlas grid side and must match TreeParams.leaf_atlas_cells. Use mat.alpha_test = 0.18: with a higher one a distant crown loses its leaves.
    """
def make_load_geometry(kind: LoadKind, max_height: typing.SupportsFloat | typing.SupportsIndex = 1.2000000476837158, seed: typing.SupportsInt | typing.SupportsIndex = 0, afar: bool = False) -> BufferGeometry:
    """
    The goods alone, standing on y = 0. None for LoadKind.Empty, and when nothing of the kind is low enough. afar is as for a pallet: the same goods.
    """
def make_load_material(kind: LoadKind) -> typing.Any:
    ...
def make_needle_frond_texture(size: typing.SupportsInt | typing.SupportsIndex = 256, seed: typing.SupportsInt | typing.SupportsIndex = 1337, base_color: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex] = [0.10999999940395355, 0.28999999165534973, 0.10000000149011612], variants: typing.SupportsInt | typing.SupportsIndex = 2) -> Texture:
    """
    RGBA conifer needle-frond alpha-cutout DataTexture. Pair with LeafStyle.Frond + BranchingMode.Whorl. `variants` is the atlas grid side and must match TreeParams.leaf_atlas_cells. Use mat.alpha_test = 0.18: with a higher one a distant crown loses its needles.
    """
def make_pallet_geometry(seed: typing.SupportsInt | typing.SupportsIndex = 0, afar: bool = False) -> BufferGeometry:
    """
    An EUR pallet, 1.2 m along x and 0.8 m along z, standing on y = 0. The colours are in the vertices. afar leaves out what is smaller than a pixel from about 12 m on. A third of the triangles are left.
    """
def make_pallet_material() -> typing.Any:
    ...
def make_rock(params: RockParams = ...) -> Rock:
    """
    Generate a rock. The same params give the same one. For a field of rocks, make a few and instance their levels.
    """
def make_sensor_mesh(surface: SurfaceMesh) -> Mesh:
    """
    The baked surface as a Mesh that ONLY THE SENSORS perceive. Add it at the SCENE ROOT, not under the cloud: the vertices are world space already.
    
    It is inert until the scene opts in with VulkanRenderer.set_sensor_only_surfaces(True); after that a lidar scan hits it, and so does any secondary view that also asks (set_view_sensor_surfaces(handle, True)). The primary camera NEVER draws it and no radiance trace sees it — the real splats render there, which is the whole point. Returns None for an empty surface.
    
    It is also an ordinary triangle Mesh, so PhysxWorld.add_static_trimesh(mesh) takes it directly: one bake is the ground for the feet and the ground for the sensors.
    """
def make_tree(params: TreeParams, skin_folder: str = '', skin_name: str = '') -> list:
    """
    One tree at four levels of detail, nearest first: the full mesh, a reduced one, a baked impostor of a few hundred triangles and a coarser one of about a hundred. Each is a dict with trunk, trunk_material, foliage, foliage_material, distance (metres from which to draw it) and triangles. skin_folder and skin_name take the textures from <folder>/<name>_bark.png, _bark_n.png, _leaf.png and _leaf_n.png; without them they are drawn in code.
    """
def make_wild_plant(plant: WildPlant, seed: typing.SupportsInt | typing.SupportsIndex, level: typing.SupportsInt | typing.SupportsIndex = 0) -> BufferGeometry:
    """
    A wild plant, its foot at the origin, the colours in the vertices: make a few and instance them with make_wild_plant_material(plant). level goes from 0, close up, to WILD_PLANT_LEVELS - 1, a few dozen triangles for far off: the same plant for the same seed, so one can take the other's place (GroundCover fades between them at the distances of wild_plant_distances()).
    """
def make_wild_plant_material(plant: WildPlant) -> typing.Any:
    """
    What this plant of make_wild_plant(), or a stand of it, is drawn with. A broad leaf is one sheet and shown from both sides; a blade of grass has two faces of its own. With another plant's material, leaves can be missing from below.
    """
def make_wild_plant_stand(plant: WildPlant, seed: typing.SupportsInt | typing.SupportsIndex, plants: typing.SupportsInt | typing.SupportsIndex, radius: typing.SupportsFloat | typing.SupportsIndex, level: typing.SupportsInt | typing.SupportsIndex = 3) -> BufferGeometry:
    """
    ``plants`` of make_wild_plant() within ``radius`` metres of the origin, as one mesh, so that a wide field takes far fewer instances. Its plants are its own and none of the single ones: use it where a field is stands from the camera on, or begins too far off for one plant to be told from the next. Where stands take over from single plants, other plants in other places would show there. Merge the single ones instead, a tile of the ground at a time: make_wild_plant(plant, seed, WILD_PLANT_LEVELS - 1) for each, with its own seed, put in its place by BufferGeometry.apply_matrix4() and all joined by merge_buffer_geometries(). Give ground_cover.placements() the ground's slope and a stand lies along it. Let it cast shadows like the levels before it, or the field turns lighter where it begins. Turf (WildPlant.Grass) closes only when it is planted evenly, the patches and the stands each one to a cell of a grid, moved about in it.
    """
def map_linear(x: typing.SupportsFloat | typing.SupportsIndex, a1: typing.SupportsFloat | typing.SupportsIndex, a2: typing.SupportsFloat | typing.SupportsIndex, b1: typing.SupportsFloat | typing.SupportsIndex, b2: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def marching_cubes(field: ScalarField, isolevel: typing.SupportsFloat | typing.SupportsIndex = 0.5) -> IsoMesh:
    """
    Extract an isosurface mesh from a ScalarField. Returns an IsoMesh.
    """
def merge_buffer_geometries(geometries: collections.abc.Sequence[BufferGeometry], use_groups: bool = False) -> BufferGeometry:
    ...
def merge_vertices(geometry: BufferGeometry, tolerance: typing.SupportsFloat | typing.SupportsIndex = 9.999999747378752e-05) -> BufferGeometry:
    ...
def nrl_sea_clutter_db(grazing_deg: typing.SupportsFloat | typing.SupportsIndex, frequency_ghz: typing.SupportsFloat | typing.SupportsIndex, sea_state: typing.SupportsFloat | typing.SupportsIndex, polarization: RadarPolarization = RadarPolarization.HH) -> float:
    """
    NRL sea clutter reflectivity sigma0 (dB m^2/m^2), Gregers-Hansen & Mital 2012.
    """
def pallet_colliders(kind: LoadKind = LoadKind.Empty, max_height: typing.SupportsFloat | typing.SupportsIndex = 1.2000000476837158, seed: typing.SupportsInt | typing.SupportsIndex = 0) -> list[ColliderBox]:
    """
    The ColliderBoxes of create_pallet() with the same arguments. Forks go in from all four sides. PhysxWorld.add_collider_boxes makes a body of them.
    """
def rad_to_deg(radians: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def rain_specific_attenuation(rain_rate: typing.SupportsFloat | typing.SupportsIndex) -> float:
    """
    Rain's one-way specific attenuation (dB/km) at rain_rate mm/h near 9.4 GHz: 0.0101 R^1.276.
    """
def rain_volume_reflectivity(rain_rate: typing.SupportsFloat | typing.SupportsIndex, wavelength: typing.SupportsFloat | typing.SupportsIndex) -> float:
    """
    Rain's radar volume reflectivity eta (1/m) at rain_rate mm/h and wavelength m (Marshall-Palmer Z = 200 R^1.6, |K|^2 = 0.93).
    """
def rand_float() -> float:
    ...
def rand_float_range(min: typing.SupportsFloat | typing.SupportsIndex, max: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def rand_float_spread(range: typing.SupportsFloat | typing.SupportsIndex) -> float:
    ...
def rand_int(low: typing.SupportsInt | typing.SupportsIndex, high: typing.SupportsInt | typing.SupportsIndex) -> int:
    ...
def rotate_equirect(texture: Texture, x_deg: typing.SupportsFloat | typing.SupportsIndex = 0.0, y_deg: typing.SupportsFloat | typing.SupportsIndex = 0.0, z_deg: typing.SupportsFloat | typing.SupportsIndex = 0.0) -> Texture:
    """
    Resample an equirect float texture by a 3D rotation (Euler XYZ degrees). For a Z-up scene with a Y-up HDRI: rotate_equirect(env, -90, 0, 0).
    """
def sea_state_from_wave_height(hs: typing.SupportsFloat | typing.SupportsIndex) -> float:
    """
    Douglas sea state of a significant wave height (m): the inverse of douglas_wave_height (0 at 0 m, 6 at 5 m and above).
    """
def select_lod(cloud: SplatCloud, camera: Camera, viewport_height_px: typing.SupportsInt | typing.SupportsIndex, target_splats_per_pixel: typing.SupportsFloat | typing.SupportsIndex = 1.0, hysteresis: typing.SupportsFloat | typing.SupportsIndex = 1.25, per_node: bool = True) -> int:
    """
    Choose what this frame draws, and write it into the cloud's submit_ranges. Returns a level index into cloud.lod_levels (not the asset's own lod number).
    
    PER NODE by default, whenever the asset carried an SSOG tree (cloud.lod_node_count > 0): every leaf of that tree gets its own level, so a near wall stays fine while the far end of the canyon coarsens. Without a tree this is the whole-cloud rule — one level for everything, then its chunks against the frustum — which is also what per_node=False forces, for A/B.
    
    target_splats_per_pixel means the same thing on both paths: splats per SCREEN pixel for the whole visible cloud. The per-node rule derives its own per-leaf threshold by dividing it by the frame's overdraw factor (the visible leaves' footprints summed over the screen area), so the total submitted count lands near target_splats_per_pixel * screen pixels by construction and the SAME argument value keeps its meaning across the switch. Raise it when the camera stands INSIDE the scan; 8 works well there.
    
    Call once per frame, before render(), with the RENDER resolution's height. The cloud carries its own hysteresis state (per node on the per-node path), so nothing has to be kept on the Python side. A cloud with no LOD table is left alone and 0 comes back.
    """
def set_log_level(category: str, level: LogLevel) -> None:
    """
    Threshold for `category` and every category below it ('vulkan' covers 'vulkan.overlay'; '*' covers all). Messages under the threshold are not produced. The default is Info. The THREEPP_LOG environment variable, when set, wins over this call.
    """
def set_log_levels(spec: str) -> bool:
    """
    Several thresholds at once, in the THREEPP_LOG form: 'vulkan.probe:debug,core:warn'. Returns False if an entry was not understood (the others still apply).
    """
def simplify_geometry(geometry: BufferGeometry, ratio: typing.SupportsFloat | typing.SupportsIndex, error: typing.SupportsFloat | typing.SupportsIndex = 0.009999999776482582) -> BufferGeometry:
    ...
def sonar_ray_directions(model: SonarModel) -> numpy.typing.NDArray[numpy.float32]:
    """
    Sensor-local unit ray directions, (beams * vertical_samples, 3), beam-major. The table a SonarSensor traces; also what to feed renderer.scan_lidar for a hand-rolled fan.
    """
def splat_points_to_field(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], cell_size: typing.SupportsFloat | typing.SupportsIndex, radius: typing.SupportsFloat | typing.SupportsIndex, max_nodes: typing.SupportsInt | typing.SupportsIndex = 8000000) -> ScalarField:
    """
    Build a union-of-balls scalar field from an (N,3) point array.
    """
def take_log() -> list[LogRecord]:
    """
    The messages captured since the last call, oldest first, as LogRecord objects. The queue keeps the newest 4096.
    """
def terrain_from_json(json: str, params: TerrainParams) -> bool:
    """
    Deserialise TerrainParams from a JSON string. Unknown keys keep current value.
    """
def terrain_load_config(path: str, params: TerrainParams) -> bool:
    ...
def terrain_save_config(path: str, params: TerrainParams) -> bool:
    ...
def terrain_to_json(params: TerrainParams) -> str:
    """
    Serialise TerrainParams to a JSON string.
    """
def voxel_downsample(points: typing.Annotated[numpy.typing.ArrayLike, numpy.float32], voxel_size: typing.SupportsFloat | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.float32]:
    """
    Voxel-downsample an (N,3) float32 point array. Returns (M,3) float32.
    """
def vulkan_available() -> bool:
    """
    True when the Vulkan loader is present at runtime. HAS_VULKAN=True + vulkan_available()=False means the wheel carries the backend but this machine has no Vulkan runtime — use GLRenderer.
    """
def vulkan_no_contraction() -> bool:
    """
    Whether shader float arithmetic is (or will be, before the first renderer) decorated NoContraction.
    """
def vulkan_set_no_contraction(enabled: bool) -> bool:
    """
    Decorate every float arithmetic result in every shader module NoContraction (GLSL `precise`), so the rendered frame replays bit for bit across processes. Call before the first VulkanRenderer; overrides THREEPP_VK_NO_CONTRACTION. Returns False (and changes nothing) once modules exist with the other value.
    """
def vulkan_validation_active() -> bool:
    """
    True once a renderer has actually installed the validation-layer messenger (layer requested via THREEPP_VULKAN_VALIDATION=1 or a debug build, AND found on the machine).
    """
def vulkan_validation_error_count() -> int:
    """
    Validation-layer ERROR messages counted since process start. Always 0 unless the layer is active — check vulkan_validation_active() first, or a 'no errors' assertion passes vacuously.
    """
def wild_plant_distances(plant: WildPlant) -> typing.Annotated[list[float], "FixedSize(3)"]:
    """
    Where levels 1, 2 and 3 take over, in metres, in a picture 1080 pixels and 50 degrees high.
    """
def write_wav(path: os.PathLike | str | bytes, samples: collections.abc.Sequence[typing.SupportsFloat | typing.SupportsIndex], sample_rate: typing.SupportsInt | typing.SupportsIndex = 44100) -> None:
    """
    Write a mono 16-bit PCM WAV file from normalised float samples in [-1, 1].
    """
Approach: BirdState  # value = <BirdState.Approach: 1>
Blade: LeafStyle  # value = <LeafStyle.Blade: 5>
Blob: LeafStyle  # value = <LeafStyle.Blob: 3>
Bush: BranchingMode  # value = <BranchingMode.Bush: 2>
Cluster: LeafStyle  # value = <LeafStyle.Cluster: 1>
Colonise: BranchingMode  # value = <BranchingMode.Colonise: 0>
Cone: CrownShape  # value = <CrownShape.Cone: 2>
CrossQuad: LeafStyle  # value = <LeafStyle.CrossQuad: 2>
Cruise: BirdState  # value = <BirdState.Cruise: 0>
Cylinder: CrownShape  # value = <CrownShape.Cylinder: 4>
EXPONENTIAL: AudioDistanceModel  # value = <AudioDistanceModel.EXPONENTIAL: 3>
Ellipsoid: CrownShape  # value = <CrownShape.Ellipsoid: 1>
Evade: BirdState  # value = <BirdState.Evade: 5>
Flare: BirdState  # value = <BirdState.Flare: 2>
Follower: BirdRole  # value = <BirdRole.Follower: 0>
Frond: LeafStyle  # value = <LeafStyle.Frond: 4>
Furrowed: BarkStyle  # value = <BarkStyle.Furrowed: 0>
HAS_AUDIO: bool
HAS_DLSS: bool
HAS_EGL: bool
HAS_FSR: bool
HAS_IMGUI: bool
HAS_PHYSX: bool
HAS_PHYSX_GPU: bool
HAS_USD: bool
HAS_VULKAN: bool
Hemisphere: CrownShape  # value = <CrownShape.Hemisphere: 3>
Hop: Gait  # value = <Gait.Hop: 0>
INVERSE: AudioDistanceModel  # value = <AudioDistanceModel.INVERSE: 1>
LINEAR: AudioDistanceModel  # value = <AudioDistanceModel.LINEAR: 2>
Lanceolate: LeafShape  # value = <LeafShape.Lanceolate: 3>
Launch: BirdState  # value = <BirdState.Launch: 4>
Leader: BirdRole  # value = <BirdRole.Leader: 1>
Leaf: LeafStyle  # value = <LeafStyle.Leaf: 6>
Lobed: LeafShape  # value = <LeafShape.Lobed: 1>
Loner: BirdRole  # value = <BirdRole.Loner: 2>
NONE: AudioDistanceModel  # value = <AudioDistanceModel.NONE: 0>
Needle: LeafStyle  # value = <LeafStyle.Needle: 7>
Ovate: LeafShape  # value = <LeafShape.Ovate: 0>
Ovoid: CrownShape  # value = <CrownShape.Ovoid: 5>
PALLET_HEIGHT: float = 0.14399999380111694
PALLET_LENGTH: float = 1.2000000476837158
PALLET_WIDTH: float = 0.800000011920929
Papery: BarkStyle  # value = <BarkStyle.Papery: 2>
Perched: BirdState  # value = <BirdState.Perched: 3>
Plated: BarkStyle  # value = <BarkStyle.Plated: 1>
Quad: LeafStyle  # value = <LeafStyle.Quad: 0>
SENSOR_ONLY_LAYER: int = 31
Serrate: LeafShape  # value = <LeafShape.Serrate: 2>
Sphere: CrownShape  # value = <CrownShape.Sphere: 0>
WILD_PLANT_LEVELS: int = 4
Walk: Gait  # value = <Gait.Walk: 1>
Whorl: BranchingMode  # value = <BranchingMode.Whorl: 1>
