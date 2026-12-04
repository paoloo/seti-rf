# Reprodução no dev2

O experimento usa dois ambientes Python 3.12. Um contém a versão avaliada de `seti-rf` e outro contém o comparador. Os pacotes de aquisição HTTP são necessários apenas para extrair os recortes públicos. As observações originais são abertas para leitura. As injeções, os arquivos HDF5 intermediários e os resultados são gravados no diretório de trabalho escolhido.

A partir de uma cópia deste workspace no servidor, em uma instalação com o módulo `venv` e `pip` disponíveis, prepare os ambientes da seguinte forma.

```bash
base=$PWD
python3 -m venv /caminho/venv-seti-rf
python3 -m venv /caminho/venv-turbo
export SCIENCE_PYTHON=/caminho/venv-seti-rf/bin/python
export TURBO_PYTHON=/caminho/venv-turbo/bin/python
"$SCIENCE_PYTHON" -m pip install numpy==2.5.5 scipy==1.18.1 h5py==3.16.0 fsspec==2026.9.0 aiohttp==3.14.5 pytest==9.2.0
"$SCIENCE_PYTHON" -m pip install "$base/software"
"$TURBO_PYTHON" -m pip install -r "$base/resultados/turbo-requisitos.txt"
```

O ambiente, a revisão do software e os hashes dos produtos estão em `resultados/ambiente.json` e nos manifestos. Os experimentos científicos usaram o código base `cd566ed`. A cópia em `software/` também contém a correção do replay. Os módulos usados nas buscas, no estudo de SNR, na coincidência e na decodificação têm o mesmo conteúdo nas duas versões. Para reproduzir com o código original, use um checkout desse commit na instalação e em `SETI_RF_SOURCE`.

```bash
curl -fL --retry 3 https://zenodo.org/records/6394603/files/GPS-L1-2022-03-27.sigmf-data -o gps.sigmf-data
frb=/caminho/recorte_interno_autorizado.fil
bash validacao/reproduzir.sh /dev/shm/seti-rf-repro-01 "$PWD/gps.sigmf-data" "$frb"
```

O arquivo interno do FRB tem 21.000.414 bytes. O recorte provém do arquivo interno do ATA. Os demais dados principais estão no arquivo público do ATA ou no Zenodo. O script verifica os hashes dos dois arquivos de entrada externos. As URLs, índices de linha e canal e hashes dos arrays públicos estão em `resultados/entradas/`, `resultados/confirmacao/entradas/` e `resultados/casos_publicados.json`. Use um diretório novo para cada reprodução. Evite misturar arquivos DAT de execuções diferentes.

## Leitura dos resultados

- `injecoes.csv` contém uma linha por trilha plantada, com semente determinada pela ordem cronológica das sessões. O campo `detected` refere-se à busca de três derivas. O livro de verdade é a entrada para casar os resultados dos dois buscadores.
- `candidatos_turbo.csv` liga cada hit do turboSETI à injeção pelo identificador dentro da data. `truth=-1` identifica um hit sem associação. `off_match` é a coincidência entre as listas de hits. `native_second_db` é o segundo maior excesso coincidente ao longo da trilha. Os arquivos DAT preservam as saídas independentes de cada feixe.
- `politicas.csv` apresenta contagens por data e no conjunto inteiro. `tp`, `fp`, `fn` e `tn` usam somente candidatos detectados que têm rótulo de injeção. A coluna `flagged` também inclui os candidatos sem rótulo. `por_snr.csv` inclui as injeções que nunca se tornaram candidatos.
- `candidatos_sem_injecao.csv` em `resultados/confirmacao/` mede o tamanho da fila nas potências originais. A origem desses hits permanece em aberto. `confirmacao.txt` registra a escolha do ponto operacional e dos recortes de confirmação.
- `gps.csv` guarda as razões de aquisição para 32 PRNs em cada época e controle. O tempo do mesmo processamento aparece nas 32 linhas. `adsb.csv` guarda uma linha por janela e `mistura.csv` registra a recuperação de uma portadora superposta ao GPS.
- A cópia entregue reúne a confirmação em `resultados/confirmacao/`. O script de reprodução escreve os resultados dessa etapa em `holdout/results/`. Para verificar os arquivos entregues no macOS, execute `cd resultados && shasum -a 256 -c SHA256SUMS`.

As versões PDF e PNG da figura podem ser regeneradas dos CSVs sem baixar os dados brutos, com `"$TURBO_PYTHON" validacao/resumir.py resultados resultados/confirmacao`. O ambiente de execução original usou o leitor remoto do sistema para baixar os recortes e usou NumPy 2.5.5 na análise. O turboSETI 2.3.2 e o blimpy 2.1.4 precisaram de NumPy 1.26.4 e setuptools 80.9.0 para concluir a busca neste host.

Para regenerar o kit de revisão cega depois de uma reprodução, execute no diretório de trabalho do servidor, com o caminho do script ajustado para sua cópia:

```bash
"$TURBO_PYTHON" /caminho/validacao/revisao_cega.py holdout/inputs holdout/results/candidatos_sem_injecao.csv revisao/avaliadores
```

A ordem embaralhada é determinística. Distribua a cada avaliador o PDF, uma ficha em branco e as instruções em `revisao/avaliadores/LEIA-ME.md`. O arquivo de correspondência fica fora desse subdiretório.

## Seguimento com a busca por trilhas

Para esta etapa, instale a cópia de `software/` na revisão `58ce464` no ambiente científico. Use um diretório novo. São suficientes os seis recortes públicos que o script baixa automaticamente. O estudo original só é necessário para a análise retrospectiva opcional da falha de julho. No dev2, usei a partição `/dev/shm`, buscas sequenciais com um único processo por execução e os dois ambientes descritos acima.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
follow=/dev/shm/seti-rf-followup-01
"$SCIENCE_PYTHON" validacao/trilhas_fracionarias.py "$follow" "$(dirname "$TURBO_PYTHON")/turboSETI"
"$SCIENCE_PYTHON" validacao/resumir_fracionarias.py "$follow/output"
"$SCIENCE_PYTHON" validacao/reavaliar_confirmacao.py /dev/shm/seti-rf-repro-01/holdout "$follow/output/retrospective.csv"
```

O escore de cada hit, o rótulo e a decisão estão em `hits.csv`. Para `tracks`, `row_evidence` e `integrated_ratio` são razões referência/alvo condicionadas à evidência mínima. O valor `-inf` indica ausência de evidência qualificada. Para `turbo`, `row_evidence` conta integrações coincidentes a 3 dB e `integrated_flag` indica coincidência das listas DAT. O campo `flagged` sempre dá a decisão final do respectivo pipeline. O denominador de recuperação está em `injections.csv`. Os orçamentos em `review_budgets.csv` contam hits não marcados por data, ordenados por escore decrescente do alvo. Confira os produtos entregues com `cd resultados/fracionarias && shasum -a 256 -c SHA256SUMS`.
