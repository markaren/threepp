
#ifdef USE_FOG

	// under a parallel projection every pixel looks straight ahead
	fogLeg = projectionMatrix[ 2 ][ 3 ] != 0.0 ? mvPosition.xyz : vec3( 0.0, 0.0, mvPosition.z );

#endif

