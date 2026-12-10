/* Optional point inputs. Original Fabric rectangle editing is retained. */
(() => {
  const timer = setInterval(() => {
    const base = window.__fabricDemo;
    if (!base || !window.fabric) return;
    clearInterval(timer);
    const {canvas, pairs} = base;
    const controls = document.getElementById('fabric-controls');
    const toggle = document.createElement('button');
    toggle.type = 'button'; toggle.textContent = 'Drag point';
    const clear = document.createElement('button');
    clear.type = 'button'; clear.textContent = 'Clear point';
    const help = document.createElement('span');
    controls.append(toggle, clear, help);
    const pickPivot=document.createElement('button'),resetPivot=document.createElement('button');
    pickPivot.type=resetPivot.type='button';pickPivot.textContent='Select rotation center';
    resetPivot.textContent='Use box center';controls.append(pickPivot,resetPivot);
    const pivots=new Map();let pickingPivot=false;
    let mode = 'rectangle', editing = true, selected = null, signature = '';
    let source = null, target = null, dragging = false, imageURL = null;
    let overlays = [];
    const dragStores = {split:new Map(),move:new Map(),rotate:new Map()};
    let splitDrags = dragStores.split;
    const nativeMode = () => ['split','move','rotate'].includes(mode);
    const pairKey = p => JSON.stringify([p.id,rectData(p.rect)]);
    function pruneDrags() {
      let changed=false;
      for(const store of Object.values(dragStores)) for(const [id,d] of store) {
        const p=pairs.find(p=>p.id===id);
        if(!p || p!==d.pair || pairKey(p)!==d.key){store.delete(id);if(store===splitDrags)changed=true;}
      }
      for(const [id,d] of pivots) {
        const p=pairs.find(p=>p.id===id);
        if(!p||p!==d.pair||pairKey(p)!==d.key){pivots.delete(id);changed=true;}
      }
      return changed;
    }
    const pointMode = () => mode === 'point' || nativeMode();
    const activePair = () => pairs.find(p => p.id === canvas.getActiveObject()?.pairId);
    const rectData = rect => ({cx:rect.getCenterPoint().x, cy:rect.getCenterPoint().y,
      w:rect.getScaledWidth(), h:rect.getScaledHeight(), angle:rect.angle || 0});
    const pivotFor=p=>pivots.get(p.id)?.point || [rectData(p.rect).cx,rectData(p.rect).cy];
    function splitGeometry() {
      if (!selected || !source || !target) return null;
      const r=rectData(selected.rect), a=r.angle*Math.PI/180, c=Math.cos(a), s=Math.sin(a);
      const local=p=>[c*(p[0]-r.cx)+s*(p[1]-r.cy),-s*(p[0]-r.cx)+c*(p[1]-r.cy)];
      const world=p=>[r.cx+c*p[0]-s*p[1],r.cy+s*p[0]+c*p[1]];
      const start=local(source),end=local(target),half=[r.w/2,r.h/2];
      const axis=Math.abs(end[0]-start[0])+1e-9>=Math.abs(end[1]-start[1])?0:1;
      const line=cut=>axis===0?[[cut,-half[1]],[cut,half[1]]]:[[-half[0],cut],[half[0],cut]];
      const projected=start.slice();projected[axis]=end[axis];
      return {axis,half,start,end,world,line,effective:world(projected),
        valid:inside(source,r)&&inside(target,r)&&half[axis]-Math.abs(start[axis])>1+1e-8&&
          half[axis]-Math.abs(end[axis])>1+1e-8,distance:Math.abs(end[axis]-start[axis])};
    }
    function helpText() {
      if(pickingPivot)return 'Click anywhere inside the image to choose the rotation center for this box.';
      if (editing) return 'Resize / rotate the source box, then click Drag point.';
      if(mode==='move')return 'Move: start inside the object box; drag anywhere in the image. Dashed green = translated box.';
      if(mode==='rotate')return 'Rotate around the white cross. Select rotation center to change it; green filled dot = effective target on the rotation circle.';
      if (mode !== 'split') return 'Drag inside the selected source box. Red = source; green = target.';
      const g=splitGeometry();
      const prefix='Split: solid red = source cut; dashed green = target cut. ';
      if (!g) return prefix+'Drag inside the box; its outer extent stays fixed.';
      if (!g.valid) return prefix+'Keep points inside and cuts more than 1 image pixel from the edges.';
      if (g.distance<1-1e-8) return prefix+'Drag at least 1 image pixel along the main axis.';
      return prefix+(g.axis===0?'Local X (left / right)':'Local Y (top / bottom)')+
        '; perpendicular movement is ignored. Hollow green = mouse target; filled green = effective target.';
    }
    function paint() {
      overlays.forEach(o => canvas.remove(o)); overlays = [];
      if(nativeMode()) {
        pruneDrags();
        const saved=[selected,source,target];
        for(const d of splitDrags.values()) {
          if(d.pair===saved[0])continue;
          selected=d.pair;source=d.source;target=d.target;paintOne();
        }
        [selected,source,target]=saved;
      }
      paintOne();
      overlays.forEach(o => canvas.add(o)); canvas.requestRenderAll();
    }
    function paintOne() {
      const options = {selectable:false, evented:false, excludeFromExport:true};
      if(mode==='rotate'&&selected) {
        const [px,py]=pivotFor(selected);
        for(const coords of [[px-6,py,px+6,py],[px,py-6,px,py+6]])
          overlays.push(new fabric.Line(coords,{...options,stroke:'white',strokeWidth:2}));
      }
      if (!pointMode() || !source || !target) return;
      let endpoint=target;
      if(mode==='move'||mode==='rotate') {
        const r=rectData(selected.rect), dest={...r};
        const line=(a,b,color,dashed=false)=>overlays.push(new fabric.Line([...a,...b],
          {...options,stroke:color,strokeWidth:2,strokeDashArray:dashed?[6,4]:null}));
        if(mode==='move') {
          dest.cx+=target[0]-source[0];dest.cy+=target[1]-source[1];
        } else {
          const [px,py]=pivotFor(selected);
          const sx=source[0]-px,sy=source[1]-py,tx=target[0]-px,ty=target[1]-py;
          const radius=Math.hypot(sx,sy);
          const delta=Math.atan2(ty,tx)-Math.atan2(sy,sx);
          if(radius>=1&&Math.hypot(tx,ty)>=1) {
            dest.angle+=delta*180/Math.PI;
            endpoint=[px+Math.cos(delta)*sx-Math.sin(delta)*sy,py+Math.sin(delta)*sx+Math.cos(delta)*sy];
            const dx=r.cx-px,dy=r.cy-py;
            dest.cx=px+Math.cos(delta)*dx-Math.sin(delta)*dy;
            dest.cy=py+Math.sin(delta)*dx+Math.cos(delta)*dy;
          }
          overlays.push(new fabric.Circle({...options,left:px,top:py,radius,
            originX:'center',originY:'center',fill:'transparent',stroke:'#94a3b8',strokeDashArray:[3,3]}));
          if(Math.hypot(target[0]-endpoint[0],target[1]-endpoint[1])>0.01)
            overlays.push(new fabric.Circle({...options,left:target[0],top:target[1],radius:5,
              originX:'center',originY:'center',fill:'transparent',stroke:'#16a34a',strokeWidth:2}));
        }
        const a=dest.angle*Math.PI/180,c=Math.cos(a),s=Math.sin(a);
        const corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y])=>
          [dest.cx+c*x*dest.w/2-s*y*dest.h/2,dest.cy+s*x*dest.w/2+c*y*dest.h/2]);
        for(let i=0;i<4;i++)line(corners[i],corners[(i+1)%4],'#16a34a',true);
      }
      if (mode === 'split') {
        const g=splitGeometry();
        if (g) {
          endpoint=g.effective;
          const segment=(a,b,color,dashed=false)=>overlays.push(new fabric.Line([...g.world(a),...g.world(b)],
            {...options,stroke:color,strokeWidth:2,strokeDashArray:dashed?[6,4]:null}));
          segment(...g.line(g.start[g.axis]),'#ef4444');
          if (g.valid) {
            // Outline both target subrectangles, with the parent's rotation.
            const limits=[-g.half[g.axis],g.end[g.axis],g.half[g.axis]];
            for(let part=0;part<2;part++) {
              const lo=limits[part],hi=limits[part+1];
              const vertices=g.axis===0?[[lo,-g.half[1]],[hi,-g.half[1]],[hi,g.half[1]],[lo,g.half[1]]]:
                [[-g.half[0],lo],[g.half[0],lo],[g.half[0],hi],[-g.half[0],hi]];
              for(let i=0;i<4;i++)segment(vertices[i],vertices[(i+1)%4],part===0?'#2563eb':'#a855f7',true);
            }
            segment(...g.line(g.end[g.axis]),'#16a34a',true);
          }
          if(Math.hypot(target[0]-endpoint[0],target[1]-endpoint[1])>0.01) {
            overlays.push(new fabric.Line([...target,...endpoint],{...options,stroke:'#16a34a',strokeDashArray:[3,3]}));
            overlays.push(new fabric.Circle({...options,left:target[0],top:target[1],radius:5,
              originX:'center',originY:'center',fill:'transparent',stroke:'#16a34a',strokeWidth:2}));
          }
        }
        help.textContent=helpText();
      }
      overlays.push(new fabric.Line([...source,...endpoint], {...options,stroke:'#facc15',strokeWidth:2}));
      for (const [point,color] of [[source,'#ef4444'],[endpoint,'#16a34a']])
        overlays.push(new fabric.Circle({...options,left:point[0],top:point[1],radius:5,
          originX:'center',originY:'center',fill:color,stroke:'white',strokeWidth:1}));
    }
    function resetPoints() { source = target = null; dragging = false; paint(); }
    function current() {
      const changed=pruneDrags();
      if (editing) selected = activePair() || pairs.find(p => p.id === selected?.id) || pairs[0];
      else selected = pairs.find(p => p.id === selected?.id) || pairs[0];
      if (!selected) { signature='';resetPoints();return null; }
      const rect = rectData(selected.rect), key = JSON.stringify([selected.id,rect]);
      if (key !== signature || changed) {
        signature = key; source=target=null;dragging=false;
        const saved=nativeMode()?splitDrags.get(selected.id):null;
        if(saved){source=saved.source;target=saved.target;}
        paint();
      }
      return rect;
    }
    function refreshControls() {
      const isPoint = pointMode();
      pickPivot.style.display=resetPivot.style.display=mode==='rotate'?'':'none';
      toggle.style.display = clear.style.display = help.style.display = isPoint ? '' : 'none';
      toggle.textContent = editing ? 'Drag point' : 'Edit rectangle';
      help.textContent = helpText();
      if(nativeMode())help.textContent+=` Active: #${selected?.id ?? '-'}; saved drags: ${splitDrags.size}.`;
      canvas.selection = !isPoint || editing;
      for (const pair of pairs) {
        pair.rect.set({selectable:!isPoint || editing,evented:!isPoint || editing});
        pair.target.set({visible:!isPoint,selectable:!isPoint,evented:!isPoint});
      }
      canvas.requestRenderAll();
    }
    function inside(point, rect) {
      const a=rect.angle*Math.PI/180,dx=point[0]-rect.cx,dy=point[1]-rect.cy;
      return Math.min(rect.w/2-Math.abs(dx*Math.cos(a)+dy*Math.sin(a)),
        rect.h/2-Math.abs(-dx*Math.sin(a)+dy*Math.cos(a))) >= 1;
    }
    function point(event) {
      const p=canvas.getPointer(event.e);
      return [p.x,p.y];
    }
    toggle.onclick = () => {
      pickingPivot=false;
      current(); editing = !editing;
      if (!editing) canvas.discardActiveObject();
      else if(selected)canvas.setActiveObject(selected.rect);
      refreshControls(); base.syncData();
    };
    clear.onclick = () => {if(nativeMode())splitDrags.delete(selected?.id);resetPoints();base.syncData();};
    pickPivot.onclick=()=>{
      current();if(!selected)return;
      pickingPivot=true;editing=false;dragging=false;canvas.discardActiveObject();
      refreshControls();base.syncData();
    };
    resetPivot.onclick=()=>{
      current();if(!selected)return;
      pickingPivot=false;pivots.delete(selected.id);dragStores.rotate.delete(selected.id);
      resetPoints();refreshControls();base.syncData();
    };
    canvas.on('mouse:down', event => {
      if(mode==='rotate'&&pickingPivot&&event.e.button===0) {
        const p=point(event);
        if(p[0]<0||p[1]<0||p[0]>canvas.getWidth()||p[1]>canvas.getHeight())return;
        if(!selected)return;
        pivots.set(selected.id,{pair:selected,key:pairKey(selected),point:p.slice()});
        dragStores.rotate.delete(selected.id);pickingPivot=false;
        resetPoints();refreshControls();base.syncData();return;
      }
      if(!pointMode()||editing||event.e.button!==0)return;
      const rect=current(), p=point(event);
      if(!rect||!inside(p,rect)){help.textContent='Start inside the selected source rectangle.';return;}
      if(mode==='rotate'&&Math.hypot(p[0]-pivotFor(selected)[0],p[1]-pivotFor(selected)[1])<1){help.textContent='Start away from the rotation center.';return;}
      source=p;target=p;dragging=true;paint();
    });
    canvas.on('mouse:move', event => {
      if(dragging){target=point(event);paint();}
    });
    canvas.on('mouse:up', event => {
      if(dragging){
        target=point(event);dragging=false;
        if(nativeMode()&&selected)splitDrags.set(selected.id,
          {pair:selected,key:pairKey(selected),source:source.slice(),target:target.slice()});
        paint();base.syncData();
      }
    });
    canvas.on('object:modified',()=>{if(pointMode()){current();paint();base.syncData();}});
    canvas.on('selection:created',()=>{if(pointMode()&&editing){current();base.syncData();}});
    canvas.on('selection:updated',()=>{if(pointMode()&&editing){current();base.syncData();}});
    // New/deleted mapping pairs inherit the selected interaction on the next sync.
    window.__rcdragPoint = {
      setMode(value) {
        pickingPivot=false;
        mode=value;splitDrags=dragStores[mode] || dragStores.split;editing=true;signature='';resetPoints();current();refreshControls();base.syncData();
      },
      observeImage(value) {
        if(value!==imageURL){imageURL=value;signature='';pivots.clear();pickingPivot=false;Object.values(dragStores).forEach(store=>store.clear());resetPoints();}
      },
      payload() {
        if(!pointMode())return null;
        const rect=current();refreshControls();
        const result={enabled:true,rect,source:dragging?null:source,target:dragging?null:target};
        if(nativeMode()) {
          result.method=mode;result.dragging=dragging||pickingPivot;
          result.regions=pairs.filter(p=>splitDrags.has(p.id)).map(p=>({
            id:p.id,rect:rectData(p.rect),source:splitDrags.get(p.id).source,target:splitDrags.get(p.id).target,
            ...(mode==='rotate'?{pivot:pivotFor(p).slice()}:{})}));
        }
        return result;
      }
    };
    window.__rcdragPoint.setMode(window.__rcdragPointMode || 'rectangle');
  },100);
})();
