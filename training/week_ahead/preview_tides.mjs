/* High and low tides at Santa Cruz (9413745, the live site's station) from NOAA's published constituents. */
import {stationsById} from '@neaps/tide-database'; import {createTidePredictor} from '@neaps/tide-predictor'; import fs from 'fs';
const S=stationsById.get?stationsById.get('noaa/9413745'):stationsById['noaa/9413745'], R=stationsById.get?stationsById.get('noaa/9413450'):stationsById['noaa/9413450'];
console.log(S.offsets); const P=createTidePredictor(R.harmonic_constituents,{offset:R.datums.MSL-R.datums.MLLW});
const fm=new Intl.DateTimeFormat('sv-SE',{timeZone:'America/Los_Angeles',dateStyle:'short',timeStyle:'short'});
const ex=(a,b)=>P.getExtremesPrediction({start:new Date(a),end:new Date(b),offsets:S.offsets}).map(e=>({t:fm.format(e.time),ft:+(e.level*3.28084).toFixed(1),hi:e.high}));
const live=JSON.parse(fs.readFileSync('/home/user/b_status/tides_cache.json')), mine=ex('2027-01-01T00:00Z','2027-01-09T12:00Z'); let n=0,mt=0,mh=0;
for(const l of live){const T=x=>Date.parse(x.replace(' ','T')+'Z')/6e4,c=mine.filter(m=>m.hi===(l.type==='high')).map(m=>[Math.abs(T(m.t)-T(l.time)),Math.abs(m.ft-l.height_ft)]).sort((a,b)=>a[0]-b[0])[0];n++;mt=Math.max(mt,c[0]);mh=Math.max(mh,c[1])}
console.log('checked',n,'worst minutes',mt,'worst ft',mh.toFixed(2));
const o={};for(let y=2023;y<2027;y++)for(const e of ex(`${y}-03-30T00:00Z`,`${y}-10-10T00:00Z`)){const[d,c]=e.t.split(' ');(o[d]??=[]).push([c,e.ft,e.hi?1:0])}
fs.writeFileSync(process.argv[2],'[\n'+Object.entries(o).map(([d,t])=>JSON.stringify({d,t})).join(',\n')+'\n]\n');console.log(Object.keys(o).length);
