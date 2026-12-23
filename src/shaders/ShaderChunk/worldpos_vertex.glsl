
#if defined( USE_ENVMAP ) || defined( DISTANCE ) || defined ( USE_SHADOWMAP ) || defined ( USE_TRANSMISSION ) || defined ( USE_PLANAR_REFLECTION ) || defined ( USE_FLOW )

	vec4 worldPosition = vec4( transformed, 1.0 );

	#ifdef USE_INSTANCING

		worldPosition = instanceMatrix * worldPosition;

	#endif

	worldPosition = modelMatrix * worldPosition;

	#ifdef USE_INSTANCE_SWAY

		worldPosition.xyz += swayOffset( transformed );

	#endif

#endif

