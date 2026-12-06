# QLoRA Laptop RTX 8 GB

Proyecto listo para afinar un modelo tipo Llama en un portátil con una GPU NVIDIA de 8 GB VRAM, 64 GB RAM DDR5 y CPU Intel i9-14900HX.

El perfil está diseñado para priorizar estabilidad: QLoRA en 4 bits, NF4, LoRA pequeño, `micro_batch_size=1`, `gradient_checkpointing` y acumulación de gradiente.

## 1. Instalación

### Linux / WSL2 recomendado

```bash
cd qlora-rtx8gb
bash install_linux_cuda.sh
```

### Windows PowerShell

```powershell
cd qlora-rtx8gb
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\install_windows_cuda.ps1
```

Los scripts instalan torch 2.13.0 desde los índices de PyTorch `cu129` (Linux) y `cu126` (Windows, donde `cu129` solo
publica ruedas hasta torch 2.9): las versiones anteriores tienen avisos de
seguridad abiertos (CVE-2026-24747 en 2.7, CVE-2026-4538 en 2.10 y CVE-2025-3000 hasta 2.12) y el índice `cu128` no
publicaba torch posterior a 2.11.0 (octubre de 2026). Si el comando falla por driver/CUDA, usa el selector oficial de PyTorch para elegir
otro índice que publique torch 2.13.0 o posterior para tu sistema y cámbialo en el script de instalación.

## 2. Login de Hugging Face

Para modelos Llama de Meta normalmente necesitas aceptar licencia y autenticarte:

```bash
hf auth login
```

También funciona el comando antiguo en algunos entornos:

```bash
huggingface-cli login
```

## 3. Formato del dataset

Guarda tus datos en JSONL. Se soportan dos esquemas.

### Prompt / respuesta

```jsonl
{"system":"Eres un asistente técnico.","prompt":"Explica QLoRA en una frase.","response":"QLoRA afina adaptadores LoRA sobre un modelo base cuantizado en 4 bits para reducir memoria."}
```

También acepta `instruction`/`input`/`output`, `question`/`answer` y `completion`.
`prompt` y `completion` pueden ser también listas de mensajes (el prompt/completion
conversacional de TRL): se entrenan como una conversación `messages`, con la pérdida solo
en la última respuesta del `assistant`. Una lista o un objeto en cualquier otro campo de
texto descarta el registro en lugar de entrenarse como su representación en texto.

Cada línea se interpreta por separado: en un mismo fichero, y entre `train_file` y `eval_file`, se pueden
mezclar los dos esquemas y claves opcionales como `system`. Una línea que no sea un objeto JSON detiene la
carga diciendo su número.

### Chat messages

```jsonl
{"messages":[{"role":"system","content":"Responde en español."},{"role":"user","content":"¿Qué guardo al final?"},{"role":"assistant","content":"Guarda el adaptador LoRA y el tokenizer; el modelo base queda referenciado aparte."}]}
```

Por defecto se entrena solo la última respuesta del `assistant`; el prompt queda enmascarado con `-100`.
Una conversación sin ningún turno `user` antes de esa respuesta se descarta: no hay pregunta que aprender a responder.

Validación: con `data.eval_file`, los registros que también están tal cual en `train_file` se quitan de la validación (con un aviso), y si no queda ninguno el entrenamiento se detiene con un error que lo dice; con `data.validation_split` (una fracción entre 0 y 1), las copias exactas de un registro van siempre al mismo lado, y la fracción se cuenta sobre registros distintos.

En los dos esquemas, si el registro no trae `system`, se usa `data.default_system_prompt`.
`train.py` lo guarda junto al adaptador (`training_prompt.json`) e `inference.py` envía ese mismo
texto si no le pasas `--system`, para que el prompt de entrenamiento y el de inferencia coincidan.
Pon `default_system_prompt: null` si no quieres ninguno; `--system "..."` lo sustituye al inferir y
`--system ""` lo quita.

Para reanudar un entrenamiento cortado: `--resume_from_checkpoint latest` (último `checkpoint-N`
de `output_dir`; si no hay ninguno, el script se detiene con un aviso antes de cargar el modelo) o la
ruta de un checkpoint concreto. `false`/`no` equivale a no pasar la opción.

## 4. Prueba rápida

```bash
source .venv/bin/activate  # Linux/WSL2
# .\.venv\Scripts\Activate.ps1  # Windows

accelerate launch --config_file accel.yaml train.py \
  --config configs/rtx8gb_llama3_2_3b.yaml \
  --train_file data/sample.jsonl \
  --output_dir outputs/smoke \
  --max_steps 5
```

## 5. Entrenamiento recomendado para tu portátil

Perfil seguro, recomendado para empezar:

```bash
accelerate launch --config_file accel.yaml train.py \
  --config configs/rtx8gb_llama3_2_3b.yaml \
  --train_file data/tu_dataset.jsonl \
  --output_dir outputs/mi_adapter_3b
```

Perfil 7B/8B ajustado a 8 GB VRAM:

```bash
accelerate launch --config_file accel.yaml train.py \
  --config configs/rtx8gb_llama7b_tight.yaml \
  --train_file data/tu_dataset.jsonl \
  --output_dir outputs/mi_adapter_7b
```

Para usar otro Llama:

```bash
accelerate launch --config_file accel.yaml train.py \
  --config configs/rtx8gb_llama7b_tight.yaml \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --train_file data/tu_dataset.jsonl \
  --output_dir outputs/mi_adapter_llama31_8b
```

## 6. Inferencia con el adaptador

```bash
python inference.py \
  --adapter_dir outputs/mi_adapter_3b/adapter \
  --prompt "Resume las ventajas de QLoRA en 3 puntos."
```

Modo interactivo:

```bash
python inference.py --adapter_dir outputs/mi_adapter_3b/adapter --interactive
```

## 7. Fusionar adaptador y modelo base

No es necesario para usarlo. Hazlo solo si quieres exportar un modelo fusionado. Usa CPU/RAM; con 64 GB RAM debería ser razonable para 7B/8B.

```bash
python merge_adapter.py \
  --adapter_dir outputs/mi_adapter_3b/adapter \
  --output_dir outputs/mi_modelo_fusionado
```

## 8. Parámetros clave para 8 GB VRAM

- `micro_batch_size: 1` debe quedarse en 1.
- Para subir batch efectivo, sube `gradient_accumulation_steps`.
- Si hay OOM, baja primero `max_seq_length` de 1024 a 768, 640 o 512.
- Si sigue fallando, usa `lora.r: 8` o `lora.r: 4` y `target_modules: auto_slim`.
- Evita `auto_full` en 7B/8B salvo que aceptes más riesgo de OOM.

## 9. Diagnóstico

```bash
python -m qlora_laptop.check_env
nvidia-smi
```

Si aparece `CUDA out of memory`, prueba:

```bash
accelerate launch --config_file accel.yaml train.py \
  --config configs/rtx8gb_llama7b_tight.yaml \
  --train_file data/tu_dataset.jsonl \
  --max_seq_length 512 \
  --gradient_accumulation_steps 24
```

## 10. Qué se guarda

La salida principal está en:

```text
outputs/.../adapter/
```

Esa carpeta contiene los pesos LoRA, configuración PEFT y tokenizer. Es la opción recomendada para versionar o compartir. No dupliques el modelo base salvo que tengas permiso y espacio.

## Licencia

[MIT](LICENSE).
