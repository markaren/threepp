
#ifdef USE_FOG

	uniform vec3 fogColor;// as authored, as it is shown: for a shader with a fog of its own
	varying vec3 fogLeg;

	#ifdef FOG_EXP2

		uniform float fogDensity;

	#else

		uniform float fogNear;
		uniform float fogFar;

	#endif

	// What gets through the scene's fog on a way of this length. It is air, as in
	// the Vulkan renderer (updateFogUbo, height_fog.glsl): FogExp2's density is its
	// extinction, a Fog's is one over its span, and it begins at the eye.
	float fogClear( float way ) {

		#ifdef FOG_EXP2

			return exp( - min( fogDensity * way, 80.0 ) );

		#else

			return exp( - min( way / max( fogFar - fogNear, 1e-4 ), 80.0 ) );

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

