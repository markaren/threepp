
#ifdef USE_FOG

	uniform vec3 fogColor;// as authored, as it is shown: for a shader with a fog of its own
	varying vec3 fogLeg;

	#ifdef FOG_EXP2

		uniform float fogDensity;

	#else

		uniform float fogNear;
		uniform float fogFar;

	#endif

	#ifdef FOG_LAYER

		varying vec3 fogFrom;

		// Scene::heightFog (AirMedium): the density at its base, its falloff, its
		// base height, and the even air under it
		uniform vec4 fogLayer;

		#ifdef FOG_TOP_NOISE

			uniform vec2 fogTop;// how far the top climbs and falls, one over its size
			uniform vec3 fogTopOffset;

		#endif

		#include <height_fog>

	#else

		#define fogFrom vec3( 0.0 )

	#endif

	// What gets through the scene's fog on a way from `from`, both in view space. It
	// is air, as in the Vulkan renderer (updateFogUbo, height_fog.glsl): FogExp2's
	// density is its extinction, a Fog's is one over its span, and it begins at the
	// eye. Scene::heightFog lays it over the ground.
	float fogClear( vec3 from, vec3 way ) {

		#if defined( FOG_LAYER )

			vec3 a = cameraPosition + ( vec4( from, 0.0 ) * viewMatrix ).xyz;
			vec3 b = a + ( vec4( way, 0.0 ) * viewMatrix ).xyz;
			float base = fogLayer.z;
			#ifdef FOG_TOP_NOISE

				base = heightFogDisplacedBaseY( b, base, fogTop.x, fogTop.y, fogTopOffset );

			#endif
			return exp( - heightFogAirLegOpticalDepth( a.y, b.y, length( way ), fogLayer.x, fogLayer.y, base, fogLayer.w ) );

		#elif defined( FOG_EXP2 )

			return exp( - min( fogDensity * length( way ), 80.0 ) );

		#else

			return exp( - min( length( way ) / max( fogFar - fogNear, 1e-4 ), 80.0 ) );

		#endif

	}

	// The fog's colour in the light that falls into it (GLFogLight): from all round,
	// and from low over the horizon round the compass, a constant and two harmonics.
	uniform vec3 fogAir[ 6 ];

	#ifndef FOG_SHOWN

		#ifdef TONE_MAPPING

			#define FOG_SHOWN( light ) toneMapping( light )

		#else

			#define FOG_SHOWN( light ) ( light )

		#endif

	#endif

	// The fog at the end of a way through it, in view space, as this shader puts out
	// its colours. Haze scatters forward: along a level way it has the light of the
	// sky beyond, up or down that of the whole sky (hazeSkyLight of the Vulkan
	// renderer).
	vec3 fogHaze( vec3 way ) {

		vec3 dir = ( vec4( way, 0.0 ) * viewMatrix ).xyz;
		float level = length( dir.xz );
		vec2 to = dir.xz / max( level, 1e-6 );
		vec3 low = fogAir[ 1 ] + to.x * fogAir[ 2 ] + to.y * fogAir[ 3 ]
			+ ( to.x * to.x - to.y * to.y ) * fogAir[ 4 ] + 2.0 * to.x * to.y * fogAir[ 5 ];
		vec3 light = mix( fogAir[ 0 ], low, smoothstep( 0.0, 0.5, level / max( length( dir ), 1e-6 ) ) );
		return linearToOutputTexel( vec4( FOG_SHOWN( max( light, vec3( 0.0 ) ) ), 1.0 ) ).rgb;

	}

#endif

