
#ifdef USE_FOG

	gl_FragColor.rgb = mix( fogColor, gl_FragColor.rgb, fogClear( length( fogLeg ) ) );

#endif

