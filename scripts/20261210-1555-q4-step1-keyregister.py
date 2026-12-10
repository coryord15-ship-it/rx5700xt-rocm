import subprocess, json, time, os

HOME = "/home/cory"
QDIR = os.path.join(HOME, "joe-link")
os.makedirs(QDIR, exist_ok=True)
queue = [
    {"id": "L0-L4", "label": "L0-L4 monitors/HIP-isolation/torch-partial/Tensile+custom GEMM capstone 5,963 GFLOPS", "state": "done"},
    {"id": "L5b", "label": "Watch page v1.4", "state": "done"},
    {"id": "F1-F19", "label": "F-series package refresh (MIT, 0.1.0-draft)", "state": "done"},
    {"id": "T1", "label": "Torch matmul via own GEMM - CLOSED SUCCESS (tests 223-227)", "state": "done"},
    {"id": "L2R", "label": "llama.cpp Linux retry - CLOSED SUCCESS (tests 228-230)", "state": "done"},
    {"id": "Q1", "label": "Q1 Qwen4-35B split-run - NVMe retry test 250: Vulkan ngl8 PASS, HIP blocked on rocBLAS wall", "state": "done"},
    {"id": "Q2", "label": "Q2 stash pretest - CLOSED SUCCESS (test 249, IPC stash 14.47 GB/s)", "state": "done"},
    {"id": "Q3", "label": "Q3 both cards together - CLOSED SUCCESS (test 265: Vulkan RPC 35B Gen 19.4 t/s beats all solo/split rates)", "state": "done"},
    {"id": "Q4", "label": "Q4 step1 running: key register in 5700 VRAM (holder IPC) vs RAM register - lookup latency single/batched + end-to-end verified fetch", "state": "running"},
    {"id": "R1", "label": "R1 rocBLAS from source for gfx1010", "state": "queued"},
]
with open(os.path.join(QDIR, "queue.json"), "w") as f:
    json.dump({"updated": time.strftime("%Y-%m-%d %H:%M:%S EST"), "items": queue}, f, indent=1)
print("queue.json written: Q3 done/test 265 CLOSED SUCCESS, Q4 step1 running", flush=True)

def run(cmd, timeout=300):
    print("$ " + cmd, flush=True)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout + p.stderr).strip()
        print(out[-3000:] if out else "(no output)", flush=True)
        print("rc=%d" % p.returncode, flush=True)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        print("TIMEOUT after %ds" % timeout, flush=True)
        return -99, ""

print("PROGRESS label=env done=0 total=5 value=header", flush=True)
run("uname -r; python3 --version; cat /opt/rocm/.info/version 2>/dev/null; date; /opt/rocm/bin/rocminfo 2>/dev/null | grep -E 'Marketing Name' | head -4", 60)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -14; free -m | head -2; df -h / | tail -1", 60)
subprocess.run("mkdir -p /home/cory/q4; rm -f /home/cory/q4/reg_handle.bin /home/cory/q4/chunk_handle.bin /home/cory/q4/holder.ready /home/cory/q4/chunks.bin", shell=True)

# Register entry (32 bytes): key u32, tier u32 (0=9070 VRAM,1=5700 VRAM,2=RAM,3=disk),
# offset u64 (byte offset inside that tier's 64-slot x 1MB chunk region), size u32 (=1MB),
# cksum u32 (FNV-1a over the chunk), pad u32 x2.
# Chunk content is a deterministic per-key pattern: byte j of chunk for key k =
# (j*131 + k*17 + 7) & 0xff, so any tier's copy can be verified byte-exact on the host.
COMMON = r'''
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
struct Entry { uint32_t key; uint32_t tier; uint64_t offset; uint32_t size; uint32_t cksum; uint32_t pad0; uint32_t pad1; };
static const int NKEYS = 1024;
static const int NSLOTS = 64;
static const size_t CHUNK = 1024*1024;
static unsigned char pat(uint32_t k, size_t j){ return (unsigned char)((j*131u + (size_t)k*17u + 7u)&0xffu); }
static uint32_t fnv(const unsigned char* p, size_t n){ uint32_t h=2166136261u; for(size_t i=0;i<n;i++){ h^=p[i]; h*=16777619u; } return h; }
static void fill_entries(Entry* e){
  unsigned char* tmp=(unsigned char*)malloc(CHUNK);
  for(int k=0;k<NKEYS;k++){
    for(size_t j=0;j<CHUNK;j++) tmp[j]=pat((uint32_t)k,j);
    e[k].key=(uint32_t)k; e[k].tier=(uint32_t)(k%4); e[k].offset=(uint64_t)(k%NSLOTS)*CHUNK;
    e[k].size=(uint32_t)CHUNK; e[k].cksum=fnv(tmp,CHUNK); e[k].pad0=0; e[k].pad1=0;
  }
  free(tmp);
}
static void fill_region(unsigned char* hostbuf){
  for(int s=0;s<NSLOTS;s++){
    // slot s holds the chunk of the first key that maps to it in each tier cycle;
    // content is verified against the ENTRY's key, so the holder/consumer fill
    // slot s with the pattern of key = s*4 + tier, done by the caller per tier.
    (void)hostbuf; (void)s;
  }
}
'''

HOLDER_CPP = COMMON + r'''
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(){
  hipSetDevice(1);
  Entry* host=(Entry*)malloc(sizeof(Entry)*NKEYS);
  fill_entries(host);
  void* reg=nullptr;
  if(hipMalloc(&reg,sizeof(Entry)*NKEYS)!=0){ printf("HOLDER REG MALLOC FAIL\n"); fflush(stdout); return 2; }
  if(hipMemcpy(reg,host,sizeof(Entry)*NKEYS,hipMemcpyHostToDevice)!=0){ printf("HOLDER REG H2D FAIL\n"); fflush(stdout); return 2; }
  // chunk region for tier 1 (5700 VRAM): slot s holds key s*4+1's chunk
  unsigned char* hb=(unsigned char*)malloc(CHUNK);
  void* region=nullptr;
  if(hipMalloc(&region,(size_t)NSLOTS*CHUNK)!=0){ printf("HOLDER CHUNK MALLOC FAIL\n"); fflush(stdout); return 2; }
  for(int s=0;s<NSLOTS;s++){
    uint32_t k=(uint32_t)(s*4+1);
    for(size_t j=0;j<CHUNK;j++) hb[j]=pat(k,j);
    if(hipMemcpy((unsigned char*)region+(size_t)s*CHUNK,hb,CHUNK,hipMemcpyHostToDevice)!=0){ printf("HOLDER CHUNK H2D FAIL slot %d\n",s); fflush(stdout); return 2; }
  }
  hipDeviceSynchronize();
  hipIpcMemHandle_t h1,h2;
  hipError_t e1=hipIpcGetMemHandle(&h1,reg);
  hipError_t e2=hipIpcGetMemHandle(&h2,region);
  printf("HOLDER ipc_get reg rc=%d chunk rc=%d\n",(int)e1,(int)e2); fflush(stdout);
  if(e1!=0||e2!=0) return 3;
  FILE* f=fopen("/home/cory/q4/reg_handle.bin","wb"); fwrite(&h1,1,sizeof(h1),f); fclose(f);
  f=fopen("/home/cory/q4/chunk_handle.bin","wb"); fwrite(&h2,1,sizeof(h2),f); fclose(f);
  f=fopen("/home/cory/q4/holder.ready","w"); fputs("ready\n",f); fclose(f);
  printf("HOLDER READY register %zu B + chunk region %zu MB on dev1 (5700 XT)\n", sizeof(Entry)*NKEYS, (size_t)NSLOTS*CHUNK/1048576); fflush(stdout);
  sleep(240);
  printf("HOLDER EXIT\n"); fflush(stdout);
  return 0;
}
'''

CONSUMER_CPP = COMMON + r'''
#include <cstdio>
#include <cstdlib>
#include <chrono>
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(){
  // ---- local tiers ----
  Entry* ram_reg=(Entry*)malloc(sizeof(Entry)*NKEYS);
  fill_entries(ram_reg);
  unsigned char* hb=(unsigned char*)malloc(CHUNK);
  // tier 2 (RAM): host chunk buffer, slot s holds key s*4+2
  unsigned char* ram_region=(unsigned char*)malloc((size_t)NSLOTS*CHUNK);
  for(int s=0;s<NSLOTS;s++){ uint32_t k=(uint32_t)(s*4+2); for(size_t j=0;j<CHUNK;j++) ram_region[(size_t)s*CHUNK+j]=pat(k,j); }
  // tier 3 (disk): file, slot s holds key s*4+3
  FILE* df=fopen("/home/cory/q4/chunks.bin","wb");
  for(int s=0;s<NSLOTS;s++){ uint32_t k=(uint32_t)(s*4+3); for(size_t j=0;j<CHUNK;j++) hb[j]=pat(k,j); fwrite(hb,1,CHUNK,df); }
  fclose(df);
  // tier 0 (9070 VRAM): slot s holds key s*4+0
  hipSetDevice(0);
  void* reg0=nullptr; void* region0=nullptr;
  hipMalloc(&region0,(size_t)NSLOTS*CHUNK);
  for(int s=0;s<NSLOTS;s++){ uint32_t k=(uint32_t)(s*4+0); for(size_t j=0;j<CHUNK;j++) hb[j]=pat(k,j); hipMemcpy((unsigned char*)region0+(size_t)s*CHUNK,hb,CHUNK,hipMemcpyHostToDevice); }
  hipDeviceSynchronize();
  // ---- open the 5700 register + chunk region via IPC ----
  hipIpcMemHandle_t h1,h2;
  FILE* f=fopen("/home/cory/q4/reg_handle.bin","rb"); if(!f){ printf("CONSUMER NO REG HANDLE\n"); return 1; }
  size_t r1=fread(&h1,1,sizeof(h1),f); fclose(f);
  f=fopen("/home/cory/q4/chunk_handle.bin","rb"); if(!f){ printf("CONSUMER NO CHUNK HANDLE\n"); return 1; }
  size_t r2=fread(&h2,1,sizeof(h2),f); fclose(f);
  printf("CONSUMER handle_bytes=%zu/%zu %zu/%zu\n", r1,sizeof(h1), r2,sizeof(h2));
  hipSetDevice(1);
  void* vreg=nullptr; void* vregion=nullptr;
  hipError_t e1=hipIpcOpenMemHandle(&vreg,h1,hipIpcMemLazyEnablePeerAccess);
  hipError_t e2=hipIpcOpenMemHandle(&vregion,h2,hipIpcMemLazyEnablePeerAccess);
  printf("CONSUMER ipc_open reg rc=%d chunk rc=%d\n",(int)e1,(int)e2); fflush(stdout);
  if(e1!=0||e2!=0||!vreg||!vregion) return 3;

  // ---- lookup latency: VRAM register, single-entry D2H per lookup ----
  const int LOOKS=2000;
  Entry one; long mism=0;
  hipSetDevice(1);
  double t0=now();
  for(int i=0;i<LOOKS;i++){ int k=i%NKEYS; hipMemcpy(&one,(unsigned char*)vreg+(size_t)k*sizeof(Entry),sizeof(Entry),hipMemcpyDeviceToHost); hipDeviceSynchronize(); if(one.key!=(uint32_t)k||one.tier!=(uint32_t)(k%4)) mism++; }
  double dt_vram_single=now()-t0;
  printf("LOOKUP vram_single_us=%.2f mismatches=%ld\n", dt_vram_single/LOOKS*1e6, mism);
  // ---- lookup latency: VRAM register, batched (one copy of the whole register) ----
  Entry* batch=(Entry*)malloc(sizeof(Entry)*NKEYS);
  t0=now();
  hipMemcpy(batch,vreg,sizeof(Entry)*NKEYS,hipMemcpyDeviceToHost); hipDeviceSynchronize();
  double copy_s=now()-t0;
  long bmism=0; volatile uint32_t sink=0;
  t0=now();
  for(int i=0;i<LOOKS;i++){ int k=i%NKEYS; Entry e=batch[k]; sink+=e.tier; if(e.key!=(uint32_t)k) bmism++; }
  double dt_local=now()-t0;
  printf("LOOKUP vram_batched_copy_ms=%.3f local_per_lookup_ns=%.1f mismatches=%ld\n", copy_s*1e3, dt_local/LOOKS*1e9, bmism);
  // ---- lookup latency: RAM register ----
  t0=now();
  for(int i=0;i<LOOKS;i++){ int k=i%NKEYS; Entry e; memcpy(&e,&ram_reg[k],sizeof(Entry)); sink+=e.tier; if(e.key!=(uint32_t)k) mism++; }
  double dt_ram=now()-t0;
  printf("LOOKUP ram_single_ns=%.1f\n", dt_ram/LOOKS*1e9);

  // ---- end-to-end: lookup + fetch 1MB chunk + verify, per tier ----
  unsigned char* vbuf=(unsigned char*)malloc(CHUNK);
  auto fetch_chunk=[&](const Entry& e)->long{
    long bad=0;
    if(e.tier==0){ hipSetDevice(0); hipMemcpy(vbuf,(unsigned char*)region0+e.offset,CHUNK,hipMemcpyDeviceToHost); hipDeviceSynchronize(); }
    else if(e.tier==1){ hipSetDevice(1); hipMemcpy(vbuf,(unsigned char*)vregion+e.offset,CHUNK,hipMemcpyDeviceToHost); hipDeviceSynchronize(); }
    else if(e.tier==2){ memcpy(vbuf,ram_region+e.offset,CHUNK); }
    else { FILE* g=fopen("/home/cory/q4/chunks.bin","rb"); fseek(g,(long)e.offset,SEEK_SET); size_t rd=fread(vbuf,1,CHUNK,g); fclose(g); (void)rd; }
    for(size_t j=0;j<CHUNK;j++) if(vbuf[j]!=pat(e.key,j)) bad++;
    if(fnv(vbuf,CHUNK)!=e.cksum) bad+=1000000;
    return bad;
  };
  const int SAMPLES=64;
  long totbad=0;
  t0=now();
  for(int i=0;i<SAMPLES;i++){ int k=(i*37)%NKEYS; Entry e; hipSetDevice(1); hipMemcpy(&e,(unsigned char*)vreg+(size_t)k*sizeof(Entry),sizeof(Entry),hipMemcpyDeviceToHost); hipDeviceSynchronize(); totbad+=fetch_chunk(e); }
  double e2e_vram=now()-t0;
  printf("E2E vram_register_total_s=%.4f per_fetch_ms=%.3f bad=%ld\n", e2e_vram, e2e_vram/SAMPLES*1e3, totbad);
  totbad=0;
  t0=now();
  for(int i=0;i<SAMPLES;i++){ int k=(i*37)%NKEYS; Entry e=ram_reg[k]; totbad+=fetch_chunk(e); }
  double e2e_ram=now()-t0;
  printf("E2E ram_register_total_s=%.4f per_fetch_ms=%.3f bad=%ld\n", e2e_ram, e2e_ram/SAMPLES*1e3, totbad);
  // per-tier fetch-only rates (register cost excluded)
  for(int tier=0;tier<4;tier++){
    Entry e; e.key=(uint32_t)(tier); e.tier=(uint32_t)tier; e.offset=0; e.size=(uint32_t)CHUNK;
    for(size_t j=0;j<CHUNK;j++) hb[j]=pat(e.key,j); e.cksum=fnv(hb,CHUNK);
    double best=1e18; long b=0;
    for(int r=0;r<5;r++){ double a=now(); b=fetch_chunk(e); double d=now()-a; if(d<best)best=d; }
    printf("FETCH tier=%d best_GBs=%.2f bad=%ld\n", tier, (CHUNK/1e9)/best, b);
  }
  printf("CONSUMER_DONE mism=%ld\n", mism+bmism);
  return (mism||bmism||totbad)?4:0;
}
'''
with open("/home/cory/q4/holder.cpp", "w") as f: f.write(HOLDER_CPP)
with open("/home/cory/q4/consumer.cpp", "w") as f: f.write(CONSUMER_CPP)

print("PROGRESS label=build done=1 total=5 value=build-holder-consumer", flush=True)
brc, _ = run("cd /home/cory/q4 && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 -o holder holder.cpp 2>&1 | tail -3 && /opt/rocm/bin/hipcc --offload-arch=gfx1010 --offload-arch=gfx1201 -o consumer consumer.cpp 2>&1 | tail -3; ls -la holder consumer", 300)

print("PROGRESS label=holder done=2 total=5 value=start-holder-wait-ready", flush=True)
holder = subprocess.Popen("cd /home/cory/q4 && ./holder > holder.log 2>&1", shell=True)
ready = 0; i = 0
for i in range(90):
    time.sleep(1)
    if os.path.exists("/home/cory/q4/holder.ready"):
        ready = 1; break
print("HOLDER_READY=%d after %ds" % (ready, i + 1), flush=True)
run("cat /home/cory/q4/holder.log; rocm-smi --showmeminfo vram 2>/dev/null | head -12", 60)

crc = -1
if ready:
    print("PROGRESS label=consumer done=3 total=5 value=run-consumer-lookups-fetches", flush=True)
    crc, _ = run("cd /home/cory/q4 && timeout 600 ./consumer", 660)

run("pkill -f '/home/cory/q4/holder' || true; sleep 2; cat /home/cory/q4/holder.log", 60)
print("PROGRESS label=clocks done=4 total=5 value=rocm-smi-end", flush=True)
run("rocm-smi --showclocks --showpower 2>/dev/null | head -14; sudo -n dmesg 2>/dev/null | grep -ci 'general protection' || true", 60)
print("PROGRESS label=done done=5 total=5 value=step1-complete", flush=True)
res = {"build_rc": brc, "holder_ready": ready, "consumer_rc": crc}
print("Q4S1 RESULTS " + json.dumps(res), flush=True)
print("VERDICT Q4-STEP1: build_rc=%d holder_ready=%d consumer_rc=%d (see LOOKUP/E2E/FETCH lines above)" % (brc, ready, crc), flush=True)
