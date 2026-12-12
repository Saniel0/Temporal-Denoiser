// Validate the standalone chart from disk, including the phase and frame readouts.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict")
const page=fs.readFileSync("rill/lighting.html","utf8")
const box=()=>({value:"",children:[],textContent:"",
  append(child){this.children.push(child)},
  replaceChildren(...children){this.children=children},
  setAttribute(name,value){this[name]=value}})
const elements=Object.fromEntries(Array.from(page.matchAll(/ id="([^"]+)"/g),([,id])=>[id,box()]))
elements.mode.value="still";elements.type.value="color";elements.frame.value="47"
elements.common.value="16";elements.measure.value="pixel";elements.init.value="history"
const window={}
const context=vm.createContext({window,document:{getElementById:id=>elements[id],createElement:box},
  Option:class{constructor(text,value){this.text=text;this.value=value}},clearInterval,setInterval})
for (const [,file,inline] of page.matchAll(/<script(?: src="([^"]+)")?>([\s\S]*?)<\/script>/g)) {
  vm.runInContext(file?fs.readFileSync("rill/"+file.split("?")[0],"utf8"):inline,context)
}
let checks=0
for(const [mode,results] of Object.entries(window.responseData)){
  elements.mode.value=mode
  elements.mode.onchange()
  assert(Object.keys(results).length>=2)
  for(const axis of ["color","energy"]){
    elements.type.value=axis
    for(const [name,stats] of Object.entries(results)){
      elements.a.value=name
      elements.a.onchange()
      for (const field of mode==='still'?['history','warm']:['history']) for (const signal of ['pixel','color','energy']){
        elements.init.value=field
        elements.measure.value=signal
        elements.measure.onchange()
        if(!stats[field]){assert.equal(elements.oldA.points,'');continue}
        const chart=elements.oldA.points.split(' ')
        assert.equal(chart.length,49)
        for(let i=0;i<49;i++){
          elements.common.value=String(i)
          elements.common.oninput()
          const value=stats[field][signal][i]
          assert(Math.abs((200-chart[i].split(',')[1])/180-value)<1e-6)
          assert(elements.histA.textContent.endsWith((100*value).toFixed(2)+'%'))
        }
      }
      assert.equal(elements.metrics.children.length,9)
      assert.equal(elements.metrics.children[1].children[1].textContent,stats[axis][47].toFixed(4))
      const points=elements.alpha.points.split(" ")
      assert.equal(points.length,96)
      for(let i=0;i<96;i++){
        elements.frame.value=String(i)
        elements.frame.oninput()
        const [x,y]=points[i].split(",").map(Number)
        assert.equal(elements.mark.x1,x)
        assert(Math.abs((160-y)/100-stats[axis][i])<1e-6)
        assert(elements.ca.textContent.endsWith(stats[axis][i].toFixed(3)))
        checks++
      }
    }
  }
}
console.log("Verified",checks,"chart samples.")
