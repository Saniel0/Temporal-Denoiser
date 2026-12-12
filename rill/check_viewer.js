// Run from the project root using python -m rill.check_viewer.
const fs=require("node:fs"), vm=require("node:vm"), assert=require("node:assert/strict")
const html=fs.readFileSync(process.argv[2] || "rill/compare.html","utf8")
const window={location:{hash:""}}
const elements=Object.fromEntries(Array.from(html.matchAll(/ id="([^"]+)"/g), ([,key])=>[key,{
  style:{}, value:"",
  replaceChildren(...options){this.options=options},
  setAttribute(name,value){this[name]=value},
  get selectedIndex(){return this.options.findIndex(o=>o.value===this.value)}
}]))
function options(id) {
  const block=html.split('<select id="'+id+'"')[1].split('</select>')[0]
  elements[id].options=Array.from(block.matchAll(/<option value="([^"]+)"( selected)?>/g), m=>({value:m[1],selected:!!m[2]}))
  elements[id].value=(elements[id].options.find(o=>o.selected)||elements[id].options[0]).value
}
for(const id of ['scene','zoom','rate'])options(id)
elements.position.value='500'
elements.time.value='22'
const context=vm.createContext({window,clearInterval,setInterval,document:{getElementById:key=>{
  assert.ok(elements[key],key)
  return elements[key]
}},Option:class{constructor(value){this.value=value}}})
for (const [,file,inline] of html.matchAll(/<script(?: src="([^"]+)")?>([\s\S]*?)<\/script>/g)) {
  vm.runInContext(file ? fs.readFileSync("rill/"+file.split("?")[0],"utf8") : inline,context)
}
const {scene,zoom,left,right,box,position,a,b,time,swap,toggle}=elements
assert.equal(a.alt,'Veil')
assert.equal(b.alt,'DLSS RR')
const cases=[]
const headers=new Map()
function measure(img,side,t) {
  assert.equal(img.alt,side.value)
  const src=img.src.split('?')[0]
  if(!headers.has(src)){
    const bytes=fs.readFileSync('rill/'+src)
    headers.set(src,[bytes.readUInt32BE(16),bytes.readUInt32BE(20)])
  }
  const [w,h]=headers.get(src)
  img.naturalWidth=w
  img.naturalHeight=h
  img.onload()
  assert(!img.failed,src+' wrong sheet dimensions')
  const z=Number(zoom.value)
  const x=-parseInt(img.style.left)/z,y=-parseInt(img.style.top)/z,size=parseInt(box.style.width)/z
  assert.equal(parseInt(img.style.width),w*z)
  assert(x>=0 && y>=0 && x+size<=w && y+size<=h)
  assert(!String(elements.rimA.points).includes('NaN'))
  return [src,x,y,size,side.value,t]
}
for(const followup of [false,true]) {
  if(followup)toggle.onclick()
  for (const opt of scene.options) {
    if(opt.disabled)continue
    scene.value=opt.value
    scene.onchange()
    const active=!elements.moment.hidden
    const frames=active?Array.from({length:1+(time.max-time.min)/time.step},(_,i)=>Number(time.min)+i*Number(time.step)):[79]
    for(const t of frames) {
      if(active){time.value=String(t);time.oninput()}
      for(const {value} of left.options) {
        left.value=value
        left.onchange()
        const crop=measure(a,left,t)
        cases.push(crop)
        swap.onclick()
        assert.deepEqual(measure(b,right,t),crop)
        swap.onclick()
        zoom.value='4'
        zoom.onchange()
        assert.deepEqual(measure(a,left,t),crop)
        zoom.value='1'
        zoom.onchange()
      }
    }
  }
}
for(const link of ['wall_near/atrium/fresco','wall_middle/fresco/nrd-relax','wall_far/veil/dlss-rr','wall_left/fresco/dlss-rr','wall_right/ochre/nrd-relax','alley/relief/recall','rings/veil/dlss-rr','rims/veil/silk','study16/silk/veil','study14/veil/glaze','pan/glaze/dlss-rr','glassalley/glaze/veil','study14/veil/lustre','pan/rim/dlss-rr','hold/glazeflow/glaze','crop16/lustre/veil','study14/crestcontrol/crest','pan/crest/dlss-rr','glassalley/crest/veil','glassrings/lustre/crest','crop16/crest/veil','glassalley/calm/crest','glassrings/tide/dlss-rr','pan/ripple/chisel','study14/calm/weft','hold/calm/lag','crop13/tide/veil','glassrings/still/nrd-relax','study14/ledge/bezel','glassalley/haven/brook','hold/cove/strand','pan/inlay/shoal','crop16/strand/bezel','glassrings/calm/nrd-relax','glassrings/shoal/nrd-relax','hold/pigment/etch','glassalley/tint/veil','study14/etch/tint','study14/anchor/etch','crop16/tint/keel','pan/splice/strand','glassrings/keel/anchor','pan/cliff/mesa','study14/flint/tint','crop16/flint/veil','glassalley/flint/mesa','glassrings/flint/crest','glassrings/topaz/tint','pan/ochre/flint','glassalley/amber/mesa','study14/ochre/topaz','crop16/amber/tint','glassrings/forge/nrd-relax','pan/sieve/veil','crop13/vault/crest','glassrings/fresco/nrd-relax','pan/fresco/ochre','crop13/fresco/veil','glassalley/fresco/kiln','glassrings/mosaic/fresco','glassrings/atrium/fresco','pan/lattice/glint','crop16/atrium/ochre','glassrings/pace/ochre','pan/orbit/veil','hold/shear/dlss-rr','crop16/pace/veil','study14/fresco/dlss-rr','study14/atrium/fresco','study16/fresco/ochre','body16/orbit/pace','dim16/atrium/fresco','study15/glint/veil','study13/sieve/lattice','rims/shear/dlss-rr','rims/relief/veil','study14/forge/ochre','rims/wick/fresco','study16/surf/wick','glassrings/gauze/linen','study14/wick/atrium','wall_middle/wick/dlss-rr']){
  window.location.hash='#'+link
  window.onhashchange()
  assert.equal([scene.value,a.alt,b.alt].join('/').toLowerCase().replaceAll(' ','-'),link)
  if(scene.value==='alley')assert.equal(elements.curveA.points.split(' ').length,47)
  if(scene.value==='rings')assert.equal(elements.rimA.points.split(' ').length,13)
}
for(const n of ['0','500','1000']){
  position.value=n
  position.oninput()
  assert.equal(elements.layer.style.width,Number(n)/10+'%')
}
a.naturalWidth=1
a.onload()
assert(a.failed && !elements.missing.hidden && a.style.visibility==='hidden')
console.log(JSON.stringify(cases))
