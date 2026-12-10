
#if NUM_CLIPPING_PLANES > 0

	vClipPosition = - mvPosition.xyz;

#endif


#ifdef USE_LOD_FADE

	{

		#ifdef USE_INSTANCING_FADE

			vec2 fade = instanceFade;

		#else

			vec2 fade = meshFade;

		#endif

		bool complement = fade.y > 0.5;
		// In 16383 steps, as VulkanRenderer: a plain f and a complement 1 - f of
		// one crossfade land on the same cut.
		float share = clamp( complement ? 1.0 - fade.x : fade.x, 0.0, 1.0 );
		float cut = floor( share * 16383.0 + 0.5 );
		vLodFade = vec2( cut, fade.y );
		// Nothing of it to draw. A shadow is not dithered: one side of a pair
		// casts it whole, the plain one while its fade is at least a half.
		bool none = complement ? cut >= 16383.0 : cut < 0.5;
		if ( lodFadeShadow ) none = complement ? 2.0 * cut >= 16383.0 : 2.0 * cut < 16383.0;
		if ( none ) gl_Position = vec4( 0.0, 0.0, 2.0, 1.0 ); // beyond the far plane

	}

#endif
