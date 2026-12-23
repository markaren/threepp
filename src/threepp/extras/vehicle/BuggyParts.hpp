// The shapes of the buggy's parts. What belongs to a wheel is made for the left side.

#ifndef THREEPP_BUGGYPARTS_HPP
#define THREEPP_BUGGYPARTS_HPP

#include "BodyKit.hpp"

#include "threepp/extras/vehicle/Buggy.hpp"

namespace threepp::vehicle::parts {

    // --- about the hub, the outside to +x
    build::Part wheel();
    build::Part brakeDisc();
    build::Part knuckle();// in front, with the caliper and the arm for the tie rod
    build::Part carrier();// at the rear

    // --- in the car's frame
    build::Part lowerArm();
    build::Part upperArm();
    build::Part trailingArm();

    // --- from one end at the origin along y to the other
    build::Part rod(float length, float radius);
    // Along x, from the end of the steering's rack to the tie rod.
    build::Part bellows(float length);
    build::Part driveShaft(float length);
    // The upper half hangs from its eye, the lower one stands on its own.
    build::Part shockBody(float length);
    build::Part shockRod(float length);
    build::Part coil(float length);

    // The hub at the origin, y to the driver, z to the top of it.
    build::Part steeringWheel();
    // The middle of its face at the origin, y up along that.
    build::Part pedal(float width);

    // Of a dial: from its axis up along z.
    build::Part needle();

    // --- all that is one piece, in the car's frame
    build::Part body(const Buggy::Params& params);
    build::Part shell(const Buggy::Params& params);// its panels, which body() has too
    // The upper corner of the bonnet's edge before the seats.
    Vector3 bonnetEdge(float x);

}// namespace threepp::vehicle::parts

#endif//THREEPP_BUGGYPARTS_HPP
