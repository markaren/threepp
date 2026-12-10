
#if NUM_CLIPPING_PLANES > 0

	varying vec3 vClipPosition;

#endif


#ifdef USE_LOD_FADE

	// Mesh::setFade and InstancedMesh::setFadeAt. The clipping chunks carry them
	// because every mesh shader includes these.
	#ifdef USE_INSTANCING_FADE

		attribute vec2 instanceFade; // fade, complement

	#else

		uniform vec2 meshFade;

	#endif

	uniform bool lodFadeShadow; // a shadow pass: whole instances, not pixels
	flat varying vec2 vLodFade; // cut, complement

#endif
