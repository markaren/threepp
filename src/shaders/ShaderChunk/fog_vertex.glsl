
#ifdef USE_FOG

	// under a parallel projection every pixel looks straight ahead
	fogLeg = projectionMatrix[ 2 ][ 3 ] != 0.0 ? mvPosition.xyz : vec3( 0.0, 0.0, mvPosition.z );

	#ifdef FOG_LAYER

		fogFrom = projectionMatrix[ 2 ][ 3 ] != 0.0 ? vec3( 0.0 ) : vec3( mvPosition.xy, 0.0 );

	#endif

#endif

