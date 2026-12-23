#if defined( USE_FLOW ) && defined( USE_TRANSMISSION )

	// The picture is as it goes to the screen, so what comes from it is added past the tone mapping
	vec3 flowThrough = vec3( 0.0 );
	if ( flowWhite < 0.5 ) {
		#if defined( USE_FOG ) && defined( FOG_EXP2 )

			flowHaze = 1.0 - exp( - fogDensity * fogDensity * fogDepth * fogDepth );

		#elif defined( USE_FOG )

			flowHaze = smoothstep( fogNear, fogFar, fogDepth );

		#endif

		vec3 here = - vViewPosition;
		vec3 toEye = isOrthographic ? vec3( 0.0, 0.0, 1.0 ) : normalize( vViewPosition );
		vec2 pixel = ( gl_FragCoord.xy - flowSceneRect.xy ) / flowSceneRect.zw;
		vec3 up = ( viewMatrix * vec4( 0.0, 1.0, 0.0, 0.0 ) ).xyz;
		vec3 straight = flowScenePoint( pixel );

		// Down the bent ray as far as the water is deep
		vec3 bent = refract( - toEye, normal, 0.75 );
		float far = min( max( vFlow.y, 0.0 ) / max( - dot( bent, up ), 0.25 ), 3.0 );
		vec2 shift = flowPixel( here + bent * far ) - pixel;
		vec2 room = mix( pixel, 1.0 - pixel, vec2( greaterThan( shift, vec2( 0.0 ) ) ) );// less of a bend where the picture ends
		vec2 seen = pixel + shift * room / max( room + abs( shift ), 1e-4 );
		vec3 bottom = flowScenePoint( seen );
		if ( bottom.z > here.z ) seen = pixel, bottom = straight;// that is something in front of the water

		// Water a finger deep has no edge to see
		float shore = smoothstep( 0.0, 0.02, abs( dot( straight - here, up ) ) );

		vec3 left = attenuationDistance > 0.0 ? pow( max( attenuationColor, vec3( 1e-3 ) ), vec3( min( distance( bottom, here ), 8.0 ) / attenuationDistance ) ) : vec3( 1.0 );
		vec2 brdf = integrateSpecularBRDF( saturate( dot( normal, toEye ) ), roughnessFactor );
		vec3 mirrored = material.specularF0 * brdf.x + material.specularF90 * brdf.y;
		float clear = transmission * ( 1.0 - flowFoam * flowing.foam );

		// The banks and the trees in it, where they are in the picture
		vec3 off = reflect( - toEye, normal );
		off = normalize( off + up * max( 0.0, 0.02 - dot( off, up ) ) );
		vec4 mirror = flowMirror( here + normal * 0.01, off );
		mirror.a *= 1.0 - smoothstep( 0.3, 0.6, roughnessFactor );

		flowThrough = flowPicture( seen ) * left * clear * ( 1.0 - mirrored ) + mirror.rgb * mirror.a * mirrored;
		flowThrough = mix( flowPicture( pixel ), flowThrough, shore );
		totalDiffuse *= mix( vec3( 1.0 ), 1.0 - left, clear ) * shore;
		totalSpecular = ( reflectedLight.directSpecular + reflectedLight.indirectSpecular * ( 1.0 - mirror.a ) ) * shore;
		diffuseColor.a = 1.0;
	}

#endif
