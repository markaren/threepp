
#if NUM_CLIPPING_PLANES > 0

	varying vec3 vClipPosition;

	uniform vec4 clippingPlanes[ NUM_CLIPPING_PLANES ];

#endif


#ifdef USE_LOD_FADE

	uniform bool lodFadeShadow;
	flat varying vec2 vLodFade; // cut, complement

#endif
