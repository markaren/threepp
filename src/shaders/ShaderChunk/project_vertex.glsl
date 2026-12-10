
vec4 mvPosition = vec4( transformed, 1.0 );

#ifdef USE_INSTANCING

	mvPosition = instanceMatrix * mvPosition;

#endif

mvPosition = modelViewMatrix * mvPosition;

#ifdef USE_INSTANCE_SWAY

	mvPosition.xyz += mat3( viewMatrix ) * swayOffset( transformed );

#endif

gl_Position = projectionMatrix * mvPosition;

