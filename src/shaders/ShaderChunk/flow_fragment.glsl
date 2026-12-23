#ifdef USE_FLOW

	FlowWater flowing = flowWater( vFlowPosition, inverseTransformDirection( normal, viewMatrix ), vFlow.zw, vFlow.x, vFlow.y,
		flow, flowTile, flowPeriod, flowTime, roughnessFactor, dFdx( vFlowPosition ), dFdy( vFlowPosition ) );
	normal = normalize( ( viewMatrix * vec4( flowing.normal, 0.0 ) ).xyz );
	roughnessFactor = flowing.roughness;

	#ifdef USE_TRANSMISSION

		if ( flowWhite > 0.5 && flowing.foam < 0.5 ) discard;

		// what the water itself scatters, seen only as far as it hides the bottom
		diffuseColor.rgb = mix( 0.03 * attenuationColor, vec3( flowFoamAlbedo * flowing.shade ), flowing.foam );

	#else

		diffuseColor.rgb = mix( diffuseColor.rgb, vec3( flowFoamAlbedo * flowing.shade ), flowing.foam );

	#endif

#endif
