#!/usr/bin/env bash
# Plano em 2 etapas do E4B: espera o 1º checkpoint depois de N/2 (fim da época 1), confere, encerra o treino e desliga o pod.
# Se o treino morrer antes, espera 10 min e desliga também (os checkpoints ficam no volume).
# Uso: parar_fim_epoca1.sh <pid_do_treino> [DRY]
PID=$1; DRY=${2:-}
OUT=/workspace/saida/gemma4_e4b_lora_cpt; TLOG=/workspace/saida/treino_gemma.log; LOG=/workspace/saida/vigia_gemma.log
SAVE=240
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(API_KEY|POD_ID)=")
log(){ echo "$(date -u '+%F %T UTC') $*" >> $LOG; }
desligar(){
  ls -la $OUT >> $LOG 2>&1
  if [ -n "$DRY" ]; then log "[modo teste] aqui o pod seria desligado"; exit 0; fi
  log "desligando o pod (stop)"
  if runpodctl stop pod "$RUNPOD_POD_ID" >> $LOG 2>&1; then log "stop enviado"; exit 0; fi
  log "stop falhou; tentando terminate (os dados do volume /workspace ficam)"
  runpodctl remove pod "$RUNPOD_POD_ID" >> $LOG 2>&1 && log "terminate enviado" || log "ERRO: não consegui desligar o pod"
  exit 0
}
log "vigia iniciado: PID $PID (pod $RUNPOD_POD_ID) ${DRY:+[modo teste]}"
N=""
while [ -z "$N" ]; do
  kill -0 "$PID" 2>/dev/null || { log "treino terminou antes de mostrar o total de passos"; sleep ${ESPERA:-600}; tail -c 3000 $TLOG | tr '\r' '\n' | tail -15 >> $LOG; desligar; }
  N=$(grep -aoE "Total optimization steps = [0-9,]+" $TLOG | head -1 | grep -oE "[0-9,]+$" | tr -d ,)
  [ -z "$N" ] && sleep 30
done
ALVO=$(( ( (N + 1) / 2 + SAVE - 1 ) / SAVE * SAVE ))
log "total de passos N=$N; fim da época 1 = passo $(( (N+1)/2 )); vou parar no checkpoint-$ALVO"
CK=$OUT/checkpoint-$ALVO
while [ ! -f $CK/trainer_state.json ]; do
  if ! kill -0 "$PID" 2>/dev/null; then
    log "ATENÇÃO: treino terminou antes do checkpoint-$ALVO. Esperando ${ESPERA:-600}s"; sleep ${ESPERA:-600}
    tail -c 3000 $TLOG | tr '\r' '\n' | tail -15 >> $LOG; desligar
  fi
  sleep 60
done
log "checkpoint-$ALVO apareceu; esperando 2 min para terminar de gravar"
sleep ${ESPERA2:-120}; sync
R=$(CUDA_VISIBLE_DEVICES="" python3 -c "
import torch,json,os;from safetensors.torch import load_file
w=load_file('$CK/adapter_model.safetensors');b=sum(1 for t in w.values() if not torch.isfinite(t).all())
need={'adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json'}
st=json.load(open('$CK/trainer_state.json'))
print(f'passo={st[\"global_step\"]} epoca={st[\"epoch\"]:.3f} tensores={len(w)} params={sum(t.numel() for t in w.values())} NaN/Inf={b} arquivos_ok={need<=set(os.listdir(\"$CK\"))}')" 2>&1 | tail -1)
log "CHECKPOINT DA ÉPOCA 1: $R"
if [ -z "$DRY" ]; then
  log "encerrando o treino (PID $PID)"; kill -TERM "$PID"; for i in $(seq 60); do kill -0 "$PID" 2>/dev/null || break; sleep 2; done
  kill -0 "$PID" 2>/dev/null && { kill -KILL "$PID"; log "treino encerrado à força"; } || log "treino encerrado"
  pkill -f "llamafactory" 2>/dev/null; sleep 5
fi
desligar
