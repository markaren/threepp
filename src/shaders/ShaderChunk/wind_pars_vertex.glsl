
#ifdef USE_INSTANCE_SWAY

	// InstancedMesh::sway with Scene::wind, the motion of threepp/objects/SwayMotion.hpp:
	// each instance is sheared about its foot by the gust passing there and a
	// quiver of its own.
	attribute vec4 instanceSway; // lean, flutter, flutter rate (rad/s), phase
	uniform vec4 swayGustSin;
	uniform vec4 swayGustCos;
	uniform vec4 swayAir;        // the way the air moves (x, z), push, the quiver's clock
	uniform float swayStrength;
	uniform mat4 swayWaves;      // column j: gust j's phase at a foot is dot( c.xy, foot ) + c.z
	uniform vec3 swayPivot;

	float swayQuantized( float rate ) { // whole turns an hour: the clock wraps without a jump
		return floor( rate * 572.957795 + 0.5 ) / 572.957795;
	}

	// Sideways travel per metre of height above the foot (x, z).
	vec2 swayShearAt( vec2 foot ) {
		float push = 0.55;
		for ( int j = 0; j < 4; j ++ ) {
			float phase = dot( swayWaves[ j ].xy, foot ) + swayWaves[ j ].z;
			push += swayGustSin[ j ] * sin( phase ) + swayGustCos[ j ] * cos( phase );
		}
		push *= instanceSway.x * swayAir.z;
		float a = sin( swayQuantized( instanceSway.z ) * swayAir.w + instanceSway.w );
		float b = sin( swayQuantized( 1.73 * instanceSway.z ) * swayAir.w + 2.73 * instanceSway.w );
		float c = sin( swayQuantized( 1.31 * instanceSway.z ) * swayAir.w + 3.41 * instanceSway.w );
		push += ( 0.62 * a + 0.38 * b ) * instanceSway.y * swayStrength;
		float side = c * instanceSway.y * 0.65 * swayStrength;
		vec2 way = swayAir.xy;
		return vec2( push * way.x - side * way.y, push * way.y + side * way.x );
	}

	// This vertex's instance, worked out once.
	vec2 swayShearHere;
	bool swayShearKnown = false;
	vec2 swayShear() {
		if ( ! swayShearKnown ) {
			vec3 foot = ( instanceMatrix * vec4( swayPivot, 1.0 ) ).xyz;
			swayShearHere = swayShearAt( ( modelMatrix * vec4( foot, 1.0 ) ).xz );
			swayShearKnown = true;
		}
		return swayShearHere;
	}

	// The world-space move of a point of the mesh. The height above the foot is
	// taken from the difference to the pivot, which keeps its precision far from
	// the origin.
	vec3 swayOffset( vec3 point ) {
		float height = ( mat3( modelMatrix ) * ( mat3( instanceMatrix ) * ( point - swayPivot ) ) ).y;
		vec2 k = swayShear();
		return vec3( k.x, 0.0, k.y ) * height;
	}

	// A view-space normal under the shear (its inverse transpose: n.y -= k . n.xz in the world).
	vec3 swayNormal( vec3 viewNormal ) {
		vec3 world = viewNormal * mat3( viewMatrix );
		return viewNormal - mat3( viewMatrix )[ 1 ] * dot( swayShear(), world.xz );
	}

#endif

#ifdef USE_GRASS_WIND

	// GrassMesh, the motion of grass_wind.comp, in the field's own frame.
	attribute float heightFrac;  // 0 at a blade's base, 1 at its tip
	uniform vec4 grassWind;      // way (x, z), strength, time

	vec3 grassSway( vec3 rest ) {
		float phase = grassWind.w * 1.6 + rest.x * 0.25 + rest.z * 0.25;
		float gust = sin( phase ) * 0.6 + sin( phase * 2.3 + 1.7 ) * 0.25;
		float bend = gust * grassWind.z * heightFrac * heightFrac;
		return vec3( grassWind.x * bend, 0.0, grassWind.y * bend );
	}

#endif
