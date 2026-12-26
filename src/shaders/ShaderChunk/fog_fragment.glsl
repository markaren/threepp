
#ifdef USE_FOG

	gl_FragColor.rgb = mix( fogHaze( fogLeg ), gl_FragColor.rgb, fogClear( length( fogLeg ) ) );

#endif

