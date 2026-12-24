from pathlib import Path
import shutil
import bentoml
from bentoml._internal.container import construct_containerfile

bento = bentoml.bentos.get("mlp_service:latest")
print("Bento:", bento.tag)
print("Модели:", [str(m.tag) for m in bento.info.all_models])
assert Path("model/tag.txt").read_text().strip() in [str(m.tag) for m in bento.info.all_models]
bentoml.bentos.export_bento(bento.tag, "mlp_service.bento")
# Контекст с тем же Dockerfile и моделями, которые готовит bentoml containerize.
with construct_containerfile(bento, enable_buildkit=True) as (ctx, dockerfile):
    shutil.copytree(ctx, "docker_bento", dirs_exist_ok=True)
print("Готовы mlp_service.bento и docker_bento/env/docker/Dockerfile")

# В базовом образе уже есть bash и сертификаты. Для этих версий пакетов
# доступны готовые колёса, поэтому сборка не требует системного компилятора.
from pathlib import Path
df = Path("docker_bento/env/docker/Dockerfile")
lines = df.read_text().splitlines()
steps = [s for s in lines if s.startswith("RUN  apt-get update") and "build-essential" in s]
if len(steps) == 1:
    lines[lines.index(steps[0])] = "ENV UV_HTTP_TIMEOUT=180 PIP_DEFAULT_TIMEOUT=180"
df.with_name("Dockerfile.wheels").write_text("\n".join(lines)+"\n")
