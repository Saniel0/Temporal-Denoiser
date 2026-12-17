// Exercise the real controls and source rectangles in both playback modes.
const assert = require("node:assert/strict")
const fs = require("node:fs")
const vm = require("node:vm")
const read = p => fs.readFileSync(__dirname + "/" + p, "utf8")
const html = read("screening.html")
const script = html.split("<script>")[1].split("</script>")[0]
const index = read("results/screening.js") + "\n" + read("results/dand.js")

for (const protocol of ["file:", "http:"]) {
  const local = protocol === "file:"
  const window = {}
  const location = {protocol, hash:"#detail_13_kinetic_mirror_gallery/pair/lattice/glint"}
  const history = {replaceState(_, __, hash) {location.hash = hash}}
  let paints = []
  const ctx = {
    drawImage(_, ...args) {paints.push(args)},
    clearRect(){}, save(){}, restore(){}, fillRect(){}, beginPath(){}, rect(){}, clip(){}
  }
  function element() {
    return {
      value:"", children:[], paused:true, duration:5, currentTime:0,
      getContext:()=>ctx, pause(){}, append(x){this.children.push(x)},
      replaceChildren(...x){this.children=x},
      get selectedOptions(){return this.children.flatMap(group=>group.children).filter(x=>x.value===this.value)}
    }
  }
  const el = Object.fromEntries([...html.matchAll(/ id="(\w+)"/g)].map(m=>[m[1],element()]))
  const document = {getElementById:k=>el[k], createElement:element}
  el.wipe.value="50"
  el.rate.value="1"
  class Option {constructor(text,value){Object.assign(this,{text,value})}}
  class Image {
    set src(url){
      const stem=url.split("/").at(-2)
      const r=window.films.find(x=>x.stem===stem)
      ;[this.naturalWidth,this.naturalHeight]=r.size
      this.onload()
    }
  }
  vm.runInNewContext(index+"\n"+script, {window,document,location,history,Image,Option,cancelAnimationFrame(){}})
  const {scene,film,layout,left,right,image}=el
  assert.equal(scene.children.flatMap(x=>x.children).length,local?20:84)
  assert.equal(left.value,"lattice")
  assert.equal(right.value,"glint")
  for(const record of window.films){
    if(!record.family && !record.crop){
      assert.deepEqual(Array.from(record.order),["noisy","ReLAX","glint","RR","reference"])
      assert.deepEqual(Array.from(record.size),[2560,616])
      assert.equal(record.columns,5)
    }
    scene.value=record.stem
    scene.onchange()
    if(!local){
      assert.ok(film.src.endsWith(record.family? record.stem+".mp4":record.stem+"/grid.mp4"))
      ;[film.videoWidth,film.videoHeight]=record.size
      film.readyState=3
      film.onloadeddata()
      el.time.value=118
      el.time.oninput()
      film.onseeked()
      el.next.onclick()
      film.onseeked()
      assert.equal(el.tick.textContent,"119 / 119")
    }else{
      assert.equal(el.tick.textContent,"079 / 119")
    }
    const s=record.side
    const row=record.size[1]/(record.order.length/record.columns)
    const header=record.family?0:64
    const rowSize=row-header/(record.order.length/record.columns)
    const box=i=>[i%record.columns*s,header+(Math.floor(i/record.columns)+1)*rowSize-s,s,s]
    for(const mode of ["grid","pair","wipe"]){
      layout.value=mode
      for(const [i,name] of record.order.entries()){
        left.value=name
        right.value=record.order.at(-1)
        paints=[]
        layout.onchange()
        assert.deepEqual([image.width,image.height],mode==="grid"?Array.from(record.size):[mode==="pair"?2*s:s,s])
        if(mode==="grid")assert.deepEqual(paints,[[0,0]])
        else{
          assert.deepEqual(paints[0].slice(0,4),box(i))
          assert.deepEqual(paints[1].slice(0,4),box(record.order.length-1))
        }
      }
    }
  }
  console.log(protocol,window.films.length,"scenes, grid, pairs, wipe and navigation OK")
}
