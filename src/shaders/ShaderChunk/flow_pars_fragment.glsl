#ifdef USE_FLOW

	uniform float flow;
	uniform float flowTile;
	uniform float flowPeriod;
	uniform float flowTime;
	uniform float flowFoam;
	uniform float flowFoamAlbedo;

	varying vec3 vFlowPosition;
	varying vec4 vFlow;// foam, depth, velocity along x and z

	#define FLOW_TAP( uv, dx, dy ) textureGrad( normalMap, uv, dx, dy )

	#ifdef USE_TRANSMISSION

		// Clear water over what is already in the frame (GLRenderer::renderFlow): the picture without it, and its depth
		uniform sampler2D flowScene;
		uniform sampler2D flowSceneDepth;
		uniform vec4 flowSceneRect;// the pixels they cover: corner, size
		uniform float flowSceneEncoded;// 1 when the picture holds sRGB
		uniform float flowWhite;// 1 while the white water is drawn into the picture

		float flowHaze = 0.0;// the fog between the eye and the water, which fog_fragment will add

		// The picture has the fog in it already: less the water's own, or it would be there twice
		vec3 flowPicture( vec2 uv ) {

			vec3 c = texture2D( flowScene, uv ).rgb;
			#ifdef USE_FOG

				c = max( c - flowHaze * fogHaze( fogLeg ), vec3( 0.0 ) ) / max( 1.0 - flowHaze, 0.01 );

			#endif
			vec3 linear = mix( pow( c * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), c * 0.0773993808, vec3( lessThanEqual( c, vec3( 0.04045 ) ) ) );
			return mix( c, linear, flowSceneEncoded );

		}

		// The point of the scene in a pixel, seen from the camera
		vec3 flowScenePoint( vec2 uv ) {

			vec3 ndc = vec3( uv, texture2D( flowSceneDepth, uv ).x ) * 2.0 - 1.0;
			if ( isOrthographic ) return vec3( ( ndc.xy - projectionMatrix[ 3 ].xy ) / vec2( projectionMatrix[ 0 ][ 0 ], projectionMatrix[ 1 ][ 1 ] ), ( ndc.z - projectionMatrix[ 3 ][ 2 ] ) / projectionMatrix[ 2 ][ 2 ] );
			float z = - projectionMatrix[ 3 ][ 2 ] / ( ndc.z + projectionMatrix[ 2 ][ 2 ] );
			return vec3( - z * ( ndc.xy + projectionMatrix[ 2 ].xy ) / vec2( projectionMatrix[ 0 ][ 0 ], projectionMatrix[ 1 ][ 1 ] ), z );

		}

		vec2 flowPixel( vec3 p ) {

			vec4 c = projectionMatrix * vec4( p, 1.0 );
			return 0.5 + 0.5 * c.xy / c.w;

		}

		// What the picture holds along a ray, alpha 0 where the ray comes toward the eye. One that leaves the picture takes
		// what is at its edge, and one that meets nothing what is far off behind it: the wood goes on there, and the
		// environment knows nothing of it.
		vec4 flowMirror( vec3 from, vec3 way ) {

			float t = 0.06, before = 0.0;
			vec2 uv = vec2( 0.5 );
			for ( int i = 0; i < 32; ++ i ) {

				vec3 at = from + way * t;
				if ( at.z > - 0.05 && ! isOrthographic ) return vec4( 0.0 );
				uv = flowPixel( at );
				if ( uv != clamp( uv, 0.0, 1.0 ) ) break;
				float behind = flowScenePoint( uv ).z - at.z;
				if ( behind > 0.0 && behind < 0.4 + 2.0 * ( t - before ) ) {

					float near = before, far = t;
					for ( int k = 0; k < 5; ++ k ) {

						float middle = 0.5 * ( near + far );
						vec3 there = from + way * middle;
						if ( flowScenePoint( flowPixel( there ) ).z > there.z ) far = middle;
						else near = middle;

					}
					uv = flowPixel( from + way * far );
					break;

				}
				before = t;
				t = t * 1.17 + 0.05;

			}
			return vec4( flowPicture( clamp( uv, 0.002, 0.998 ) ), 1.0 );

		}

	#endif

#endif
