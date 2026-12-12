"use strict";
// Positions and offsets here are in metres. Forward, left and up are the ego axes.
const VehicleCamera = (() => {
  const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const unit = a => { const n=Math.hypot(...a); return a.map(v=>v/n); };
  function pose(a,b,t) {
    const forward=unit(mix(a.forward,b.forward,t));
    const left=unit(cross(mix(a.up || [0,0,1],b.up || [0,0,1],t),forward));
    const up=cross(forward,left), origin=mix(a.ego,b.ego,t);
    return {origin,forward,left,up,
            at:(x,y,z)=>origin.map((v,i)=>v+x*forward[i]+y*left[i]+z*up[i])};
  }
  function view(car,mode,azimuth,pitch,zoom) {
    const {forward,left,up}=car;
    const heading=forward.map((v,i)=>v*Math.cos(azimuth)+left[i]*Math.sin(azimuth));
    const right=cross(heading,up);
    let position, sight;
    if(mode==="driver"){
      position=car.at(.65,0,1.55);
      sight=heading.map((v,i)=>v*Math.cos(pitch)+up[i]*Math.sin(pitch));
    }else{
      const target=car.at(6,0,.7);
      sight=heading.map((v,i)=>v*Math.cos(pitch)+up[i]*Math.sin(pitch));
      position=target.map((v,i)=>v-zoom*sight[i]);
    }
    return {position,right,up:cross(right,sight),back:sight.map(v=>-v)};
  }
  return {pose,view,near:.15,far:650};
})();
