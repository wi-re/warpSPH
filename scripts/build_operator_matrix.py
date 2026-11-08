#!/usr/bin/env python3
"""Build the reviewed frontend/core operator capability matrix without imports.

Source presence and qualification are separate. The checked-in curation maps
logical operations to Warp definitions and backend routes. Evidence records
contain test outcomes; only passing, explicitly mapped tests color a mode.
"""
from __future__ import annotations
import argparse,ast,copy,csv,fnmatch,hashlib,html,json,re,subprocess
from collections import Counter
from pathlib import Path

KINDS={'wp.kernel','wp.func','wp.func_grad','wp.func_replay'}
MODES=('primal','backward','vjp','jvp')
DISPLAY_MODES=('primal','backward_vjp','jvp')
BACKENDS=('warp','cpp','cuda')
STATES={'native','torch','partial','missing','unsupported','na','declared','unverified'}

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def implementation_digest(root):
    entries=[(p.relative_to(root).as_posix(),digest(p)) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in {'.py','.h','.cuh','.cpp','.cu','.json'}]
    return hashlib.sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest()
def revision(path):return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
def scan(root,repository):
    definitions=[]
    for path in sorted(root.rglob('*.py')):
        tree=ast.parse(path.read_text());relative=path.relative_to(root).as_posix()
        class Visitor(ast.NodeVisitor):
            def __init__(self):self.stack=[]
            def visit_FunctionDef(self,node):
                name='.'.join((*self.stack,node.name))
                for decorator in node.decorator_list:
                    kind=ast.unparse(decorator.func if isinstance(decorator,ast.Call) else decorator)
                    if kind not in KINDS:continue
                    definitions.append(dict(id=f'{repository}:{relative}:{name}:{node.lineno}',repository=repository,path=relative,
                        name=name,kind=kind,line=node.lineno,end_line=node.end_lineno,source_sha256=digest(path),
                        backward_disabled=any(isinstance(decorator,ast.Call) and k.arg=='enable_backward' and isinstance(k.value,ast.Constant) and k.value.value is False for k in getattr(decorator,'keywords',[]))))
                self.stack.append(node.name);self.generic_visit(node);self.stack.pop()
            visit_AsyncFunctionDef=visit_FunctionDef
        Visitor().visit(tree)
    return definitions

def matches(rule,path):return any(fnmatch.fnmatchcase(path,p) for p in rule['patterns'])
def selector_parts(selector):
    repository,rest=selector.split(':',1);path,sep,test=rest.partition('::')
    return repository,path,test if sep else ''
def verify_selector(selector,roots):
    repository,path,test=selector_parts(selector);source=roots[repository]/path
    if not source.is_file():raise ValueError(f'Evidence source missing: {selector}')
    if test:
        name=test.split('[',1)[0]
        if name not in {n.name for n in ast.walk(ast.parse(source.read_text())) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}:
            raise ValueError(f'Evidence test missing: {selector}')

def qualify(claim,backend,evidence):
    matches_=[]
    for run in evidence['runs']:
        if backend not in run['backends']:continue
        if claim.get('require_precision') and run.get('precision')!=claim['require_precision']:continue
        found=[]
        for selector in claim['tests']:
            repo,path,test=selector_parts(selector)
            if repo!=run['repository']:continue
            prefix=repo+':'+path+'::'+test
            cases=[case for case in run['tests'] if (case['id']==prefix or case['id'].startswith(prefix+'[') or (not test and case['id'].startswith(prefix)))]
            passed=[case for case in cases if case.get('passed',case.get('outcome')=='passed')]
            failed=[case for case in cases if case.get('failed',0) or case.get('errors',0) or case.get('outcome') in ('failed','error')]
            if passed and not failed:found.append(dict(test=selector,passed=sum(case.get('passed',1) for case in passed)))
        if found:matches_.append(dict(run=run['id'],tests=found,scope=claim.get('scope','')))
    return matches_

def combine_reverse(support):
    """One reverse implementation, with both validation views retained.

    A merged cell's background tier must be checked by both scalar backward
    and weighted VJP. Its details keep every individual validation record.
    """
    backward,vjp=support['backward'],support['vjp']
    common={c['tier'] for c in backward['checks']} & {c['tier'] for c in vjp['checks']}
    if any(cell['state'] not in ('native','torch','partial') for cell in (backward,vjp)):
        common=set()
    checks=[dict(tier=tier) for tier in sorted(common)]
    return dict(state=backward['state'] if backward['state']==vjp['state'] else 'partial',
                checks=checks,components=dict(backward=backward,vjp=vjp))


def build(frontend,core,curation,evidence):
    repositories={'frontend':frontend,'core':core}
    roots={'frontend':frontend/'src/warpSPH','core':core/'src/warpSPHCore'}
    definitions=sum((scan(path,name) for name,path in roots.items()),[])
    records=[];assigned=set();rules=curation['rules']
    # Exact file rules override broad family rules. Two equally specific
    # owners are rejected instead of silently assigning a definition twice.
    for repository in repositories:
        files=sorted({d['path'] for d in definitions if d['repository']==repository and d['kind']=='wp.kernel'})
        for path in files:
            owners=[r for r in rules if r['repository']==repository and matches(r,path)]
            if not owners:raise ValueError(f'Unreviewed Warp kernel source: {repository}:{path}')
            def score(r):return max((len(p.replace('*',''))+10000*(not any(x in p for x in '*?['))) for p in r['patterns'] if fnmatch.fnmatchcase(path,p))
            owners.sort(key=score,reverse=True)
            if len(owners)>1 and score(owners[0])==score(owners[1]):raise ValueError(f'Ambiguous owners: {path}')
            rule=owners[0]
            id=rule['id']+(':'+Path(path).stem if rule.get('expand_files') else '')
            record=next((r for r in records if r['id']==id),None)
            if record is None:
                record=copy.deepcopy(rule);record['id']=id;record['sources']=[];record['definitions']=[]
                if rule.get('expand_files'):record['name']=Path(path).stem.removeprefix('wp_')
                records.append(record)
            record['sources'].append(path)
            for d in definitions:
                if d['repository']==repository and d['path']==path:
                    record['definitions'].append(d['id'])
                    if d['kind']=='wp.kernel':assigned.add(d['id'])
    # Additional public routes with a Torch-only reference (e.g. fused Owen).
    for rule in rules:
        if not rule['patterns']:
            record=copy.deepcopy(rule);record.update(sources=[],definitions=[]);records.append(record)
    for record in records:
        record.setdefault('port_scope','required')
        if record['port_scope'] not in ('required','deferred'):raise ValueError('Invalid port scope: '+record['port_scope'])
        for source in record['native_sources']:
            repository=record['repository']
            if source.startswith('warpSPHCore:'):repository='core';source=source.split(':',1)[1]
            if not (roots[repository]/source).is_file():raise ValueError(f'Native source missing: {repository}:{source}')
        for claim in record['evidence']:
            for selector in claim['tests']:verify_selector(selector,repositories)
        for backend in BACKENDS:
            for mode in MODES:
                state=record['support'][backend][mode]
                if state not in STATES:raise ValueError(f'Invalid support state: {state}')
                checks=[]
                if state not in ('missing','unsupported','na','unverified','declared'):
                    for claim in record['evidence']:
                        if backend in claim['backends'] and mode in claim['modes']:
                            runs=qualify(claim,backend,evidence)
                            if runs:checks.append(dict(tier=claim['tier'],scope=claim.get('scope',''),runs=runs))
                record['support'][backend][mode]=dict(state=state,checks=checks)
        for backend in BACKENDS:
            support=record['support'][backend]
            reverse=combine_reverse(support)
            record['support'][backend]={'primal':support['primal'],'backward_vjp':reverse,'jvp':support['jvp']}
        record.pop('evidence');record.pop('patterns');record.pop('expand_files',None)
    for definition in definitions:
        owners=[r for r in records if definition['id'] in r['definitions']]
        definition['owners']=[r['id'] for r in owners]
        if owners:definition['category']=owners[0]['category']
        else:
            rules_for_helper=[r for r in rules if r['repository']==definition['repository'] and matches(r,definition['path'])]
            if rules_for_helper:definition['category']=rules_for_helper[0]['category']
            elif definition['path'].startswith(('kernels/','math/')):definition['category']='Kernel / math helpers'
            elif definition['path'].startswith('crk/'):definition['category']='CRK'
            elif definition['path'].startswith('modules/reconstruction/'):definition['category']='Reconstruction'
            elif definition['path'].startswith('modules/riemann/'):definition['category']='Godunov / Riemann'
            else:definition['category']='Core utilities' if definition['repository']=='core' else 'Frontend helpers'
    kernels={d['id'] for d in definitions if d['kind']=='wp.kernel'}
    if assigned!=kernels:raise ValueError('Kernel coverage is incomplete')
    records.sort(key=lambda r:(r['category'],r['repository'],r['name']))
    native_ad_gaps={scope:[r['id'] for r in records if r['port_scope']==scope and any(r['support'][backend][mode]['state'] in ('missing','partial') for backend in ('cpp','cuda') for mode in ('backward_vjp','jvp'))] for scope in ('required','deferred')}
    return dict(schema_version=2,display_modes=DISPLAY_MODES,date='2026-11-08',repositories={k:dict(root=str(p),commit=revision(p),implementation_tree_sha256=implementation_digest(roots[k])) for k,p in repositories.items()},
        definitions=definitions,records=records,evidence=evidence,native_ad_gaps=native_ad_gaps,
        counts={k:dict(Counter(d['kind'] for d in definitions if d['repository']==k)) for k in repositories},
        methodology=dict(unit='Logical operator/launch family; all serial/tiled/factory kernel definitions are enumerated below each row.',
            backward_vjp='One reverse implementation; scalar backward and weighted VJP checks are retained separately under components. A colored merged tier requires both checks.',
            backward='Autograd backward to a scalar loss.',vjp='Weighted reverse cotangent product (torch.autograd.grad); not a blanket claim of torch.func.vjp support.',
            jvp='Registered forward dual and/or explicit JVP API, subject to row notes.',
            colors='G=actual gradcheck; T=operator toy/oracle/finite-difference check; S=actual accepted simulation steps. Badges retain all tiers; background uses highest tier S>G>T.',
            limits='Evidence is per backend and mode. Primal simulation evidence never qualifies derivatives. Passing rejection tests do not establish a numerical path. Gray means declared/unverified, not checked.',
            helpers='Every decorated wp.func/func_grad/replay is in the source inventory. Inlined helper definitions do not acquire artificial standalone autograd APIs; they are qualified through owning operators.',
            native_routes='Torch marks a shared Torch AD/integer route under that backend selection; it is not a compiled C++/CUDA product kernel. Partial means an explicitly bounded input/kernel/policy scope.'))


def render_html(data):
    payload=json.dumps(data,separators=(',',':')).replace('<','\\u003c')
    template=Path(__file__).with_name('operator_matrix_template.html').read_text()
    return template.replace('/* MATRIX_DATA */',payload)


def render_markdown(data):
    lines=['# Operator backend capability matrix','',
      'Open [the colored matrix](index.html). Machine-readable [matrix data](matrix.json) and [flat CSV](matrix.csv) accompany it.','',
      'As of 8 November 2026. Scope: both frontend and core source packages, including serial/tiled and nested/factory Warp kernel definitions.','',
      '**Color key:** 🟦 G = actual gradcheck, 🟧 T = toy/oracle/finite-difference check, 🟩 S = accepted simulation steps. Each mode keeps all applicable badges. Unchecked/declared paths remain gray; missing native paths are red. Simulation evidence in a primal cell never applies to its derivative cells.','',
      'Backward/VJP is one reverse-mode capability. Cell details retain scalar-backward and weighted-VJP checks separately; the background tier requires both. Weighted VJP via autograd does not imply universal `torch.func.vjp` compatibility. JVP may use explicit APIs or classic forward duals; read each row\'s scope. `Torch` means a shared Torch route, not a native product kernel.','',
      f"Inventory: {len(data['records'])} logical rows; "+'; '.join(f"{repo}: {counts.get('wp.kernel',0)} kernels / {sum(v for k,v in counts.items() if k!='wp.kernel')} helper/adjoint definitions" for repo,counts in data['counts'].items())+'.','',
      f"Required native AD gaps: {len(data['native_ad_gaps']['required'])}; deferred native AD gaps: {len(data['native_ad_gaps']['deferred'])}. All ACSPH (generic JST/residual and dynGPUSPH wrappers) is deferred by user direction on 8 November 2026. Deferral does not change capability cells or qualify any missing path.",'',
      'All decorated definitions and source hashes are included in `matrix.json`. Inlined helpers are listed in the matrix source inventory; they are qualified through their owning operators rather than assigned fictitious standalone derivative APIs.','',
      '| Category | Repository / operator | Warp P / B+V / J | C++ CPU P / B+V / J | CUDA P / B+V / J |','| --- | --- | --- | --- | --- |']
    labels={'native':'yes','torch':'Torch','partial':'partial','missing':'MISSING','unsupported':'unsupported','na':'n/a','declared':'declared?','unverified':'unchecked'}
    for r in data['records']:
        cells=[]
        for backend in BACKENDS:
            parts=[]
            for mode in DISPLAY_MODES:
                cell=r['support'][backend][mode];tiers={c['tier'] for c in cell['checks']}
                marks=''.join(mark for tier,mark in [('gradcheck','🟦G'),('toy','🟧T'),('simulation','🟩S')] if tier in tiers)
                parts.append(labels[cell['state']]+(' '+marks if marks else ''))
            cells.append(' / '.join(parts))
        lines.append('| '+r['category']+' | '+r['repository']+' / '+r['name']+(' (deferred)' if r['port_scope']=='deferred' else '')+' | '+' | '.join(cells)+' |')
    lines+=['','Source pins:']
    for name,r in data['repositories'].items():lines+=['',f"- {name}: `{r['commit']}` at `{r['root']}`."]
    lines+=['', 'Regenerate from the frontend checkout with `python scripts/build_operator_matrix.py --core /path/to/warpSPHCore`; append `--check` to verify generated files. The checked-in `qualification.json` is the reviewed contract mapping; `evidence.json` stores compact outcomes and links to immutable raw run receipts. No simulation, package import or external evidence directory is required to build this documentation.', '', 'The interactive row details contain test selectors, run outcomes, limitations and source definitions. A colored cell is evidence for its stated tested subset, not proof of every input/kernel policy or full simulation differentiation.']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--core',type=Path,required=True)
    parser.add_argument('--output',type=Path);parser.add_argument('--check',action='store_true')
    args=parser.parse_args();out=args.output or args.frontend/'docs/operator_capabilities'
    curation=json.loads((out/'qualification.json').read_text());evidence=json.loads((out/'evidence.json').read_text())
    data=build(args.frontend,args.core,curation,evidence)
    # Code hashes define the source snapshot; a later docs-only commit can
    # legitimately have a different HEAD without changing capability evidence.
    existing=out/'matrix.json'
    if args.check and existing.exists():
        previous=json.loads(existing.read_text())
        for repo in data['repositories']:data['repositories'][repo]['commit']=previous['repositories'][repo]['commit']
    content={'matrix.json':json.dumps(data,indent=2)+'\n','index.html':render_html(data),'README.md':render_markdown(data)}
    import io
    buffer=io.StringIO();writer=csv.writer(buffer,lineterminator='\n');writer.writerow(['repository','category','operator','backend','mode','support','gradcheck','toy','simulation','scope','port_scope'])
    for r in data['records']:
        for b in BACKENDS:
            for m in DISPLAY_MODES:
                cell=r['support'][b][m];tiers={x['tier'] for x in cell['checks']}
                writer.writerow([r['repository'],r['category'],r['name'],b,m,cell['state'],*('yes' if t in tiers else '' for t in ('gradcheck','toy','simulation')),r['notes'],r['port_scope']])
    content['matrix.csv']=buffer.getvalue()
    if args.check:
        for name,text in content.items():
            if not (out/name).exists() or (out/name).read_text()!=text:raise SystemExit(f'Out-of-date matrix artifact: {name}')
    else:
        out.mkdir(parents=True,exist_ok=True)
        for name,text in content.items():(out/name).write_text(text)
    print(json.dumps(dict(rows=len(data['records']),counts=data['counts'],checked=args.check)))
if __name__=='__main__':main()
