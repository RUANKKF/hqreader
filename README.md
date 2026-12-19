# hqreader

Leitor de quadrinhos para Windows que dá **auto-zoom nos balões de fala**, recortando cada balão com o **formato exato** (máscara de segmentação, não caixa), na **ordem de leitura**.

> O YACReader não possui API de plugins; por isso o hqreader é um leitor **complementar**, que abre os mesmos arquivos (.cbz/.cbr).

## Instalação

Requer Python 3.13+ (funciona em CPU, sem GPU NVIDIA).

```powershell
pip install -r requirements.txt
```

Na primeira execução o modelo `kitsumed/yolov8m_seg-speech-bubble` (`model.pt`) é baixado do Hugging Face. O `requirements.txt` usa o torch de CPU.

CBR/RAR: instale o [7-Zip](https://7-zip.org) ou o UnRAR (procurados no PATH, em `C:\Program Files\7-Zip`, WinRAR e YACReader). Sem nenhuma ferramenta, o programa mostra um aviso (só para CBR); CBZ/ZIP/pastas funcionam sempre.

## Uso

```powershell
python hqreader.py "C:\quadrinhos\edicao.cbz"
python hqreader.py "C:\quadrinhos\mangá.cbr" --manga
```
ou `run.bat arquivo`. Também dá para abrir com **Ctrl+O** (arquivo), **Ctrl+Shift+O** (pasta) ou arrastando e soltando.

A detecção roda em segundo plano nas próximas páginas e é guardada em `%LOCALAPPDATA%\hqreader` (JSON por quadrinho, chave = hash do arquivo + página), então reabrir é instantâneo. A escolha ocidental/mangá também é lembrada por arquivo.

## Atalhos

| Tecla | Ação |
|---|---|
| Espaço / → / clique | próximo balão (depois do último, próxima página) |
| ← / Backspace / clique direito | balão anterior |
| PageDown / PageUp | próxima / anterior página |
| Esc | volta à página inteira |
| Z | liga/desliga o modo balão |
| M | alterna ordem ocidental (esq→dir) / mangá (dir→esq) |
| F11 | tela cheia |
| Ctrl+O / Ctrl+Shift+O | abrir arquivo / pasta |

Ordem de leitura: os balões são agrupados em linhas por sobreposição vertical e ordenados da esquerda para a direita (ou direita para esquerda no modo mangá).

## "Abrir com" no Windows

1. Botão direito num `.cbz` → **Abrir com** → **Escolher outro aplicativo** → **Procurar outro aplicativo neste PC**.
2. Selecione `run.bat` desta pasta (ou crie um atalho para `pythonw.exe "C:\caminho\hqreader.py"`).
3. Marque **Sempre usar este aplicativo** se quiser. Repita para `.cbr`.

## Limitações

- O modelo pode deixar passar alguns balões (e detecta só balões de fala, não caixas de narração).
- A primeira detecção de cada página leva alguns segundos em CPU.
