// Running water (MeshStandardMaterial::flow), for both renderers: gbuffer.frag includes this file, and so does
// meshphysical_frag. The surface's mesh carries what the water does (its speed, its foam, its depth), and the material's
// normal map holds what it looks like up close: ripples in rg (a normal's x and z), their height in b, a foam in a.
//
// The patterns lie over the ground and are carried along in runs that fade into one another, so that no run is long enough
// to stretch. What stands still and what moves is the water's own: a ripple runs upstream at its wave speed, so on slow
// water the ripples stay where they are, and only foam goes as fast as the water does.
//
// The includer defines FLOW_TAP( uv, dx, dy ), the map with its gradients.

struct FlowWater {
	vec3 normal;    // in the world
	float foam;     // how much of the surface is white
	float shade;    // the foam's own light and dark
	float roughness;// of the ripples too small to be seen
};

// One pattern, carried at `v` tiles a second. The mix of two runs is stretched back to the contrast of one.
vec4 flowPattern( vec2 at, vec2 v, float turn, float period, vec2 dx, vec2 dy ) {

	float a = fract( turn ), b = fract( turn + 0.5 );
	float w = abs( 1.0 - 2.0 * a );
	vec2 begin = vec2( 0.754877, 0.569840 );
	vec4 one = FLOW_TAP( at - v * ( ( a - 0.5 ) * period ) + fract( begin * floor( turn ) ), dx, dy );
	vec4 two = FLOW_TAP( at - v * ( ( b - 0.5 ) * period ) + fract( begin * ( floor( turn + 0.5 ) + 0.5 ) ), dx, dy );
	return ( mix( one, two, w ) - 0.5 ) / sqrt( w * w + ( 1.0 - w ) * ( 1.0 - w ) ) + 0.5;

}

// The same for a foam, which goes with the water: where that is fast it tears, and a long run would draw the pattern out
// into marble. There the runs are short.
vec4 flowTorn( vec2 at, vec2 v, float clock, float shift, float period, float fast, vec2 dx, vec2 dy ) {

	vec4 calm = vec4( 0.5 ), wild = vec4( 0.5 );
	if ( fast < 1.0 ) calm = flowPattern( at, v, clock / period + shift, period, dx, dy );
	if ( fast > 0.0 ) wild = flowPattern( at + 0.5, v, 2.8 * clock / period + shift, period / 2.8, dx, dy );
	return ( mix( calm, wild, fast ) - 0.5 ) / sqrt( fast * fast + ( 1.0 - fast ) * ( 1.0 - fast ) ) + 0.5;

}

// How much of a pattern's detail a pixel is too wide for
float flowLost( vec2 dx, vec2 dy ) {

	float texels = 512.0 * sqrt( max( min( dot( dx, dx ), dot( dy, dy ) ), 1e-12 ) );
	return smoothstep( 2.5, 7.0, log2( texels ) );

}

// How rough the water is, in patches, as eddies come up from below and pass on
float flowPatchy( vec3 p, vec2 v, float tile, float period, float time, vec3 px, vec3 py ) {

	vec2 wide = p.xz / ( 5.3 * tile );
	vec2 widex = px.xz / ( 5.3 * tile ), widey = py.xz / ( 5.3 * tile );
	return clamp( flowPattern( wide, v / ( 5.3 * tile ), time / ( 2.6 * period ), 2.6 * period, widex, widey ).b, 0.0, 1.0 );

}

// Rough where it is fast, and more so where it is shallow for its speed; nearly a mirror where it stands
float flowRough( float speed, float depth, float strength, float patchy ) {

	float rough = 0.07 + 0.93 * smoothstep( 0.05, 1.2, speed );
	if ( depth > 0.0 ) rough *= mix( 0.75, 1.15, smoothstep( 0.2, 1.0, speed / sqrt( 9.81 * max( depth, 0.02 ) ) ) );
	return rough * strength * mix( 0.45, 1.35, smoothstep( 0.25, 0.75, patchy ) );

}

// The tilt of level water's ripples along x and z, before the roughness scales it. Two sizes of them, of which the longer
// runs the faster against the stream; fine is the smaller one's pattern.
vec2 flowRipples( vec3 p, vec2 v, float shift, float tile, float period, float time, vec3 px, vec3 py, out vec4 fine ) {

	float speed = length( v );
	vec2 way = v / max( speed, 1e-3 );
	vec2 slow = way * max( 0.0, speed - 0.6 ), quick = way * max( 0.0, speed - 0.3 );
	float small = 0.31 * tile;
	vec2 turned = vec2( 0.8 * p.x - 0.6 * p.z, 0.6 * p.x + 0.8 * p.z );// the small ones lie askew
	vec2 tx = vec2( 0.8 * px.x - 0.6 * px.z, 0.6 * px.x + 0.8 * px.z ), ty = vec2( 0.8 * py.x - 0.6 * py.z, 0.6 * py.x + 0.8 * py.z );
	vec2 a = flowPattern( p.xz / tile, slow / tile, time / period + shift, period, px.xz / tile, py.xz / tile ).xy * 2.0 - 1.0;
	fine = flowPattern( turned / small, vec2( 0.8 * quick.x - 0.6 * quick.y, 0.6 * quick.x + 0.8 * quick.y ) / small, 1.7 * time / period + shift, period / 1.7, tx / small, ty / small );
	vec2 b = fine.xy * 2.0 - 1.0;
	return 0.75 * a + 0.55 * vec2( 0.8 * b.x + 0.6 * b.y, - 0.6 * b.x + 0.8 * b.y );

}

// p a point of the surface and N its normal, in the world; v the water's velocity along x and z in m/s; foam 0..1;
// depth in metres, 0 unknown; px and py the derivatives of p over a pixel.
FlowWater flowWater( vec3 p, vec3 N, vec2 v, float foam, float depth, float strength, float tile, float period, float time, float roughness, vec3 px, vec3 py ) {

	// Over the ground where it is level; down the face where it is steep, drawn out into streaks along the fall
	float level = smoothstep( 0.55, 0.80, abs( N.y ) );
	bool across = abs( N.z ) > abs( N.x );
	float down = clamp( - ( N.x * v.x + N.z * v.y ) / max( abs( N.y ), 0.08 ), - 5.0, 5.0 );
	const float drawn = 0.3;

	float speed = length( v );
	float patchy = flowPatchy( p, v, tile, period, time, px, py );
	float rough = flowRough( speed, depth, strength, patchy );

	float fast = smoothstep( 0.5, 1.1, speed );

	// Each place a little out of step with the next, or the whole stream would breathe at once
	float shift = 0.6 * patchy;

	vec3 tilt = vec3( 0.0 );
	float lost = 0.0;
	vec2 foamy = vec2( 0.0 );// the foam's pattern, and a finer one in it

	if ( level > 0.0 ) {

		vec4 fine;
		vec2 s = flowRipples( p, v, shift, tile, period, time, px, py, fine );
		tilt += level * vec3( s.x, 0.0, s.y );
		lost += level * ( 0.65 * flowLost( px.xz / tile, py.xz / tile ) + 0.35 * flowLost( px.xz / ( 0.31 * tile ), py.xz / ( 0.31 * tile ) ) );// (a turn leaves the lengths)
		vec4 f = flowTorn( p.zx / tile, v.yx / tile, time, shift + 0.25, period, fast, px.zx / tile, py.zx / tile );
		foamy += level * vec2( 0.5 + 0.88 * ( f.a - 0.5 ) + 0.47 * ( fine.a - 0.5 ), fine.x * 2.0 - 1.0 );

	}

	if ( level < 1.0 ) {

		vec2 at = across ? p.xy : p.zy, run = vec2( across ? v.x : v.y, down );
		vec2 dx = across ? px.xy : px.zy, dy = across ? py.xy : py.zy;
		at.y *= drawn, run.y *= drawn, dx.y *= drawn, dy.y *= drawn;
		float fine = 0.7 * tile;
		vec4 f = flowPattern( at / fine, run / fine, 1.6 * time / period + shift, period / 1.6, dx / fine, dy / fine );
		vec2 s = 0.8 * ( f.xy * 2.0 - 1.0 );
		tilt += ( 1.0 - level ) * ( across ? vec3( s.x, 0.3 * s.y, 0.0 ) : vec3( 0.0, 0.3 * s.y, s.x ) );
		lost += ( 1.0 - level ) * flowLost( dx / fine, dy / fine );
		foamy += ( 1.0 - level ) * vec2( f.a, f.x * 2.0 - 1.0 );

	}

	FlowWater w;
	tilt *= rough;
	w.normal = normalize( N + tilt - dot( tilt, N ) * N );

	// The pattern's value at a point is the share of it that is less foamy: foam that covers a share s lies where it is
	// over 1 - s. Thin at its edges, and lying in the hollows of the ripples.
	foam = clamp( foam, 0.0, 1.0 );
	float over = foamy.x - ( 1.0 - foam );
	float froth = smoothstep( - 0.14, 0.26, over ) * min( 1.0, 5.0 * foam ) * mix( 0.65, 1.0, foam );
	w.shade = clamp( 0.62 + 0.55 * clamp( over, 0.0, 0.7 ) + 0.16 * foamy.y, 0.0, 1.0 );

	// and between it, the air that was driven under: a paleness without a pattern, and little of it where there is little
	// water to hold it
	float air = 0.5 * smoothstep( 0.1, 0.9, foam );
	if ( depth > 0.0 ) air *= 1.0 - exp( - 4.0 * depth );
	w.foam = 1.0 - ( 1.0 - froth ) * ( 1.0 - air );
	w.shade = mix( 0.5, w.shade, froth / max( w.foam, 1e-3 ) );

	// What the pixel cannot show of the ripples blurs the reflection
	float slope = 0.3 * rough;
	w.roughness = min( 0.5, pow( pow( roughness, 4.0 ) + lost * slope * slope, 0.25 ) );
	w.roughness = mix( w.roughness, 0.6, froth );
	return w;

}
