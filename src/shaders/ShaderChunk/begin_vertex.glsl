
vec3 transformed = vec3( position );

#ifdef USE_GRASS_WIND

	transformed += grassSway( position );

#endif

#ifdef USE_ALPHAHASH

	vPosition = vec3( position );

#endif
