
#ifdef USE_MORPHTARGETS

	uniform float morphTargetBaseInfluence;
	uniform float morphTargetInfluences[ MORPHTARGETS_COUNT ];

	// one layer per morph target; highp because GLSL ES 3.00 gives array samplers no default precision
	uniform highp sampler2DArray morphTargetsTexture;

	// a vertex's position in a target (offset 0), or its normal (offset 1)
	vec3 getMorph( const in int morphTargetIndex, const in int offset ) {

		int texelIndex = gl_VertexID * MORPHTARGETS_TEXTURE_STRIDE + offset;
		int width = textureSize( morphTargetsTexture, 0 ).x;

		ivec3 morphUV = ivec3( texelIndex % width, texelIndex / width, morphTargetIndex );
		return texelFetch( morphTargetsTexture, morphUV, 0 ).xyz;

	}

#endif
