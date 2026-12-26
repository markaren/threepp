
#ifdef USE_FOG

	uniform vec3 fogColor;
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

#endif

