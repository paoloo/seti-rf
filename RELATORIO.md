# Quanto trabalho de revisão o seti-rf pode poupar sem perder candidatos?

**Relatório experimental · 4 de dezembro de 2026 · Allen Telescope Array (ATA)**

**Há material para um artigo de software e métodos para SETI.** Em dois recortes de confirmação, o turboSETI produziu 180 candidatos após a injeção de sinais. A coincidência convencional entre suas listas de hits deixaria 105 para revisão. Acrescentar a evidência do seti-rf deixaria 65. Dos 40 candidatos adicionais que sairiam da fila, 26 eram interferências simuladas, um era um sinal protegido e 13 tinham origem sem rótulo. Esse é o resultado que justifica o artigo. Ele quantifica tanto o ganho quanto o custo da decisão.

A triagem preservou **58 de 59 protegidos detectados (98,3%)**. A busca e a triagem juntas recuperaram **58 de 192 protegidos injetados (30,2%)**. A maior perda aconteceu antes de a triagem receber os candidatos. O uso sustentado por estes dados é priorizar revisão e guardar a evidência associada a cada candidato. A segurança de descartar sinais em produção continua em aberto.

O seguimento comparou dois pipelines completos em três novos recortes. Com o mesmo orçamento de 82 revisões, a nova busca colocou **82 protegidos à frente do avaliador**, ante **79** no pipeline anterior. A fila completa da nova busca continha 168 protegidos entre 193 candidatos.

## Desenho e dados

Avaliei o bundle no commit `cd566edb2a035cfc7f127d1d10a5691a389f77d8` em `dev2` (`dev-coyote2`). O seti-rf lê potência em filterbank e procura excessos por integração. Em pares de feixes, registra se há excesso simultâneo no feixe de referência. Os módulos para formas de onda usam tensões complexas ou envelopes amostrados. Essa distinção importa porque uma linha em um filterbank pode coincidir com a faixa de um serviço sem revelar o protocolo que a produziu.

| Conjunto | Unidade analisada | Pergunta |
|---|---|---|
| ATA, campanha 3I/ATLAS, 3, 8 e 9 de julho de 2025 | Primeiro scan escolhido de cada data, dois feixes, 12 integrações × 65.536 canais por feixe, 576 injeções | Escolher o ponto operacional e medir o efeito do comparador e da densidade |
| ATA, 5 e 10 de julho | Dois outros scans, mesma dimensão, 384 injeções, posição interna da banda, sementes novas | Testar o limiar escolhido em dados reservados |
| Mesmos cinco pares, sem injeções | Saída real da busca por trilhas | Medir a fila natural sem atribuir origem a hits desconhecidos |
| Dois eventos publicados de 3I/ATLAS | Janelas das figuras 7 e 8, 19 integrações, dois feixes | Confrontar a triagem com exemplos de interferência identificados na literatura |
| ATA, FRB 20220912A | Recorte original de 1 s, 1.344 canais, 15.625 integrações | Medir quanto do excesso de potência de um pulso observado sobreviveria ao mascaramento |
| GPS L1 C/A, HFDL e ADS-B | Uma gravação pública com referência independente, uma captura do bundle e envelopes sintéticos de mensagem conhecida | Medir reconhecimento, falsos alarmes e limites por forma de onda |

Cada recorte de 3I/ATLAS cobre 125 kHz e 201,33 s por feixe. Os canais têm 1,90735 Hz e cada integração dura 16,777216 s. A exploração começou no primeiro canal dos arquivos, próximo de 1.287,75 ou 6.663,75 MHz. A confirmação começou no canal 16.777.216, próximo de 4.007,75 MHz. Conferi a igualdade das grades dos feixes, as máscaras e as coordenadas registradas. Os arquivos de origem e os hashes dos recortes permitem repetir a seleção. Os dados da campanha são públicos. [Arquivo do ATA](https://bldata.berkeley.edu/ATLAS/ATA_ATLAS/) · [Descrição da observação e do filtro espacial, Sheikh et al.](https://doi.org/10.3847/1538-3881/ae6651)

### Como se forma a fila

Em cada data plantei 192 trilhas em regiões de frequência separadas, distribuídas igualmente entre quatro geometrias. Duas representavam sinais a preservar, uma exclusiva do feixe alvo e outra com uma cópia de amplitude de excesso normalizada a 10% na referência. As outras duas representavam interferência, presente nos dois feixes durante as 12 integrações ou presente no alvo durante as 12 e na referência em apenas duas. A cópia de referência podia se deslocar em até um canal. A deriva foi sorteada entre −1, 0 e +1 canal por integração, aproximadamente −0,114, 0 e +0,114 Hz/s. As potências foram somadas diretamente ao fundo observado em cópias independentes dos arquivos.

Para os seis níveis nominais de SNR (4, 8, 12, 24, 64 e 160), somei por integração uma potência igual ao nível dividido por √12 e multiplicado pela dispersão robusta local (1,4826 × MAD num bloco de 1.024 canais). Esses níveis descrevem a amplitude plantada. A SNR estimada pelo turboSETI tem sua própria normalização. As injeções ocupam um canal inteiro por integração e não modelam espalhamento subcanal, cintilação ou um padrão de feixe calibrado.

O **comparador principal** foi o turboSETI 2.3.2 em CPU, executado separadamente nos dois feixes com SNR mínima 8, deriva de 0 a 0,13 Hz/s em módulo, um bloco de frequência e sem supressão do canal DC. A fila inicial contém os hits cegos do alvo. A regra convencional marca um hit quando encontra uma trilha na lista da referência com as duas extremidades a até dois canais de distância. O casamento com a verdade usa a mesma tolerância nas extremidades. Os rótulos não entram na busca.

A **regra adicional** usa o leitor público `PairedFilterbanks`. Para cada integração da trilha detectada, mede o excesso de potência no canal previsto do alvo e no melhor canal da referência a até um canal de distância. Cada excesso é relativo à mediana de seu feixe em um bloco de 8.192 canais. A regra marca uma trilha quando os dois feixes excedem o limiar em pelo menos duas integrações. Somo essas marcações às do comparador. A lista completa fica disponível para auditoria. A associação de pixels à trilha e a simulação da fila estão nos scripts do estudo.

Escolhi **3 dB** após a exploração e fixei esse valor antes de abrir os dois recortes de confirmação. Os resultados a outros limiares descrevem a curva. “Redução da fila” conta registros que sairiam da revisão prioritária, incluindo os sem rótulo. “Retenção condicional” divide os protegidos ainda prioritários pelos protegidos que a busca detectou. “Recuperação final” usa todos os protegidos plantados no denominador. A experiência não cronometrou revisores. [Decisão de confirmação](validacao/confirmacao.txt)

## Retenção e carga de revisão

| Conjunto e política | Fila inicial → revisão | Redução | Protegidos retidos entre detectados | Recuperação final dos protegidos |
|---|---:|---:|---:|---:|
| Exploração, coincidência convencional | 192 → 139 | 27,6% | 98/98 | 98/288 (34,0%) |
| Exploração, convencional + seti-rf a 3 dB | 192 → 113 | 41,1% | 98/98 | 98/288 (34,0%) |
| Confirmação, coincidência convencional | 180 → 105 | 41,7% | 59/59 | 59/192 (30,7%) |
| **Confirmação, convencional + seti-rf a 3 dB** | **180 → 65** | **63,9%** | **58/59 (98,3%)** | **58/192 (30,2%)** |
| Confirmação, convencional + seti-rf a 2 dB | 180 → 47 | 73,9% | 43/59 (72,9%) | 43/192 (22,4%) |

Na confirmação, a contribuição incremental foi de **22,2 pontos percentuais** em relação à fila inicial, ou **38,1% dos 105 registros** que ainda seriam revisados pelo comparador. Em 5 de julho, a fila caiu de 47 para 31 e os 29 protegidos detectados seguiram para revisão. Em 10 de julho, caiu de 58 para 34 e seguiram 29 de 30. A perda foi a injeção 173, com SNR nominal 160 e cópia a 10% na referência. Um sinal forte que aparece fracamente no segundo feixe pode satisfazer a regra de interferência.

Entre os 125 hits de confirmação associados a injeções, a regra conjunta marcou 60 interferências e um protegido, deixou seis interferências na fila e preservou 58 protegidos. Isso dá **precisão de 60/61 (98,4%)**, **taxa de falsos positivos de 1/59 (1,7%)** e **taxa de falsos negativos de 6/66 (9,1%)**, condicionadas à detecção e ao rótulo. A sensibilidade às interferências detectadas foi 60/66 (90,9%). Dos 55 hits sem associação, 54 seriam marcados e exigiriam rotulagem independente para entrar no cálculo de precisão. Uma associação de interferência já existia no teste sem injeção (10 de julho, ID 87). Excluindo-a, a precisão passa a 59/60 e a sensibilidade, a 59/65. A conclusão sobre os 59 protegidos permanece a mesma.

Para indicar a incerteza de contagem, o intervalo de Wilson de 95% para 58/59 é 91,0–99,7% e, para 60/66, 81,6–95,8%. Essas referências binomiais tratam tentativas como independentes. As injeções de cada data compartilham o fundo, e duas datas de confirmação são insuficientes para estimar a variabilidade entre campanhas. [Contagens por data, regra e limiar](resultados/politicas.csv)

![Retenção condicional versus redução da fila, e recuperação final versus SNR](resultados/retencao.png)

**Figura 1.** À esquerda, cada curva começa com coincidência espacial e acrescenta o seti-rf em limiares de 12 a 1,5 dB. O círculo aberto marca 3 dB. À direita, a recuperação inclui as perdas de detecção. A busca de três derivas utiliza outra normalização e mostra como mudar o comparador altera o resultado. [Figura vetorial](resultados/retencao.pdf)

### Sensibilidade, densidade e dados sem injeção

| SNR nominal da trilha | Protegidos retidos/injetados, exploração | Protegidos retidos/injetados, confirmação |
|---:|---:|---:|
| 4 | 0/48 | 0/32 |
| 8 | 0/48 | 0/32 |
| 12 | 0/48 | 0/32 |
| 24 | 8/48 | 2/32 |
| 64 | 42/48 | 25/32 |
| 160 | 48/48 | 31/32 |

A tabela usa turboSETI seguido da regra a 3 dB. Até o nível 12, nenhum protegido chegou à triagem. Repeti as 576 injeções exploratórias, com as mesmas trilhas e os mesmos fundos, dividindo cada grupo de 192 em oito execuções de 24. Os totais de detecção e a matriz de decisão a 3 dB se repetiram. Essa verificação testa a densidade de injeções e reutiliza as mesmas observações. [Resultados por SNR e geometria](resultados/por_snr.csv)

Uma segunda busca cega integrou a potência ao longo das três derivas plantadas, normalizou os blocos localmente e reteve máximos acima de oito dispersões robustas. Na exploração, produziu 425 hits, 414 deles associados a injeções. Nesse comparador, o acréscimo de coincidência por pixel a 3 dB não reduziu mais a fila que a comparação integrada com a referência. O ganho incremental observado com turboSETI depende, portanto, da informação que o primeiro estágio já utiliza. Usar precisamente as três derivas plantadas favorece essa busca auxiliar e limita comparações de sensibilidade entre buscadores.

Nos três recortes exploratórios originais, o turboSETI retornou zero hits no alvo. Nos dois recortes originais de confirmação, retornou **61**. A regra convencional marcaria **48/61** e a conjunta, **60/61** (37/37 em 5 de julho e 23/24 em 10 de julho). Esse teste mede redução sobre uma fila natural. Sem classificação independente, a precisão nessa fila e o tempo humano poupado são desconhecidos. [Hits naturais da confirmação](resultados/confirmacao/candidatos_sem_injecao.csv)

## Formas de onda conhecidas e controles

**GPS L1 C/A gravado.** Usei os primeiros 80 ms de uma gravação pública a 4 milhões de amostras complexas/s. Estévez identificou independentemente sete códigos de satélite nesses mesmos 80 ms com GNSS-DSP-tools. Avaliei cada época de 1 ms nos 32 PRNs, até ±6 kHz de Doppler, passos de 500 Hz e razão entre o pico principal e o secundário de pelo menos 4. O seti-rf encontrou pelo menos um PRN de referência em **80/80 épocas**. Das 560 combinações positivas PRN–época, recuperou 312 (55,7%) e perdeu 248 (44,3%). Os 312 relatos corresponderam à referência e houve **0/2.000** relatos nos demais PRNs. Seis dos sete PRNs apareceram pelo menos uma vez. O PRN 2 nunca cruzou o limiar. Em 80 permutações pareadas das amostras, houve **0/2.560** relatos. É uma gravação com épocas correlacionadas. A aquisição independente integra 80 ms e sua lista é referência para o trecho, sem uma medida independente da visibilidade de cada PRN em cada milissegundo. [Gravação de Estévez](https://doi.org/10.5281/zenodo.6394603) · [Aquisição independente e lista de PRNs](https://destevez.net/2022/03/timing-sdr-recordings-with-gps/)

**ADS-B e HFDL.** Injetei no ruído complexo uma mensagem DF17 de referência, modulada em posição de pulso, com 48 realizações por nível. A SNR aqui é a razão entre potência de pico do pulso e potência média do ruído IQ. A 12 dB, 25/48 mensagens foram recuperadas com os bytes corretos e a posição inicial a até uma amostra. A 15 e 18 dB foram 48/48 em cada nível. De −3 a 9 dB foram 0/240. Nenhuma das 768 janelas de controle com tom ou ruído gerou uma mensagem válida. O experimento cobre uma mensagem e um modelo de receptor. Na captura de rádio HFDL já usada no desenvolvimento, o decodificador reconheceu um quadro de 1.200 bit/s e falhou no CRC. O controle permutado produziu zero quadros. Isso sustenta reconhecimento de enquadramento nessa captura e deixa a recuperação do conteúdo sem validação. [Tentativas ADS-B](resultados/adsb.csv) · [Replay HFDL](resultados/hfdl.json)

**Coexistência de um sinal protegido com GPS.** Acrescentei uma portadora estreita às mesmas 80 épocas de GPS, com potência 15 dB abaixo da potência IQ média, em um canal de FFT sorteado dentro do lóbulo principal. Um detector cego de máximos locais (potência acima de 16 vezes a mediana espectral) encontrou a portadora no canal correto em **80/80** épocas, contra **0/80** antes da injeção. O máximo global continuou em outro canal nas 80 épocas. O reconhecedor também encontrou GPS em **80/80** misturas. Um veto de todo o recorte por presença de GPS teria perdido **todas as 80 portadoras** detectadas. O relatório de um protocolo precisa indicar onde há evidência e a qual candidato essa evidência pode ser atribuída. [Experimento de coexistência](resultados/mistura.csv)

## Casos radioastronômicos documentados

No evento da figura 8 de Sheikh et al., a busca independente com turboSETI recuperou uma trilha a 5.197,461795 MHz, com deriva +0,227 Hz/s, SNR de 15,20 no alvo e 12,18 na referência. O resultado é consistente com a interpretação publicada de interferência. Na janela de ±250 Hz em torno do centro do gráfico, o seti-rf encontrou **zero pixels acima de 3 dB no alvo**. A 1,5 dB houve sete coincidências em seis integrações dentro da janela. A contagem da janela pode incluir coincidências fora da trilha. Nesse caso, a integração ao longo da deriva é decisiva. No evento de banda mais larga da figura 7, perto de 1.626,676 MHz, o seti-rf encontrou 253 excessos no alvo a 3 dB e zero coincidências na janela de ±500 Hz. Nossa configuração do turboSETI não produziu hit no alvo desse recorte. Os dois casos foram escolhidos pela publicação e servem para examinar mecanismos de falha. [Artigo e figuras 7–8](https://doi.org/10.3847/1538-3881/ae6651) · [Janelas, hashes e contagens](resultados/casos_publicados.json)

No recorte de FRB 20220912A, repeti o ensaio legado de retenção com DM fornecida de 219,81 pc cm⁻³, janela de 5 ms e seleção do máximo após dedispersão. O máximo começou na integração 677 no topo da banda. Excluir os pixels que excedem 2 dB deixaria **91,59%** do excesso de potência do pulso (194 pixels da janela marcados). A 3 dB restariam **99,83%** (dois pixels), e a partir de 4 dB restariam 100% (zero pixels). É uma medição de potência com linha de base fixa em um pulso conhecido. A busca não foi repetida às cegas após o mascaramento. [Resultado completo do FRB](resultados/frb.json)

## Tempo de processamento

As medições usaram CPU AMD EPYC 9334 em Linux, Python 3.12.3 e um thread para OpenMP e OpenBLAS. O diretório de trabalho dos recortes públicos ficava em memória. A tabela informa medianas. Inicialização, armazenamento e volume de saída afetam a transferência para o observatório.

| Operação no dev2 | Trabalho medido | Tempo |
|---|---|---:|
| CLI seti-rf, SIGPROC do FRB | 21 milhões de pixels, 1 s observado, 1.265 registros a 3 dB, três processos novos | 0,994 s |
| CLI seti-rf, par HDF5 | 12 × 65.536 pixels por feixe, 201,33 s observados, 3.946 registros a 1,5 dB, três processos novos | 0,212 s |
| Comparação nativa dos feixes em Python | Mesmo tamanho de par, materialização de evidência coincidente em memória, 36 medições na exploração | 0,054 s |
| Busca auxiliar de três derivas | Leitura e integração nos dois feixes, mesmas 36 medições | 0,113 s |
| turboSETI em CPU | Uma execução por feixe no teste de densidade e originais, 54 medições | 0,033 s |
| Aquisição GPS | 32 PRNs e 25 bins Doppler por época de 1 ms | 0,179 s |
| ADS-B | Detecção, demodulação e CRC por janela de 576 amostras | 1,02 ms |

O recorte SIGPROC consumiu aproximadamente um segundo de processamento para cada segundo observado. A aquisição GPS consumiu cerca de 179 vezes a duração da época. Os dados apoiam o uso de sondas sob demanda em candidatos selecionados. Avaliar observação contínua requer medir a taxa de chegada dos candidatos, I/O do observatório, fila de processamento e distribuição de latências sob carga. [CLI de ponta a ponta](resultados/desempenho.json) · [Tempos por execução](resultados/tempos.csv)

## O artigo que estes dados sustentam

A contribuição defensável é mostrar **quanto a evidência adicional de interferência muda a fila de um buscador existente e qual sinal relevante paga esse custo**. Já há estudos de eficiência por injeção e recuperação e uma análise multifeixe publicada para a própria campanha do ATA. O diferencial aqui é acompanhar o mesmo identificador da detecção até a decisão, comparar com uma busca executada no mesmo dado e testar a coexistência de uma forma de onda conhecida com um candidato protegido. Um título possível é *Candidate retention and review workload in evidence-assisted radio-frequency interference triage at the Allen Telescope Array*. [Margot et al., estudo de injeção e recuperação](https://seti.ucla.edu/jlm/publications/Margot21.aj161.technosignatures.pdf) · [Sheikh et al., análise multifeixe do ATA](https://doi.org/10.3847/1538-3881/ae6651)

Para tornar a submissão mais forte, a próxima medição de maior valor é uma **revisão cega da fila natural** por dois avaliadores. Preparei as 61 ocorrências em ordem embaralhada. Cada avaliador recebe os mesmos dados e registra classificação, incerteza e tempo antes de ver a decisão do seti-rf. A discordância e os casos marcados por apenas uma regra merecem inspeção. Em seguida, repetir o protocolo em outra campanha, com vazamento entre feixes medido e formas de deriva fracionárias, permitiria testar generalização. Para alegar identificação de transmissores em operação, faltam mais gravações independentes com rótulos e cutouts de tensão ligados aos hits do telescópio. [Kit de revisão cega](revisao/avaliadores/)

Uma segunda execução integral no dev2 reproduziu byte a byte as tabelas de políticas e de recuperação por SNR. O bundle tem instalação e testes funcionais. Preparei uma versão instalável do replay de voltagem, com evidência por ID, continuidade quando o manifesto pede uma sonda desconhecida e verificação de sobreposição de RF para GPS. A suíte original passou em 40 testes e a wheel modificada passou em 41. O executável instalado encaminhou os cinco IDs do replay, inclusive os casos de lacuna, expiração e sintonia incompatível. O checkout de origem fica fora da área gravável desta sessão. A melhoria está na cópia de trabalho e num patch cuja aplicação foi verificada contra a origem. Para uma publicação de software, também é preciso documentar a proveniência e os termos das capturas de terceiros e assegurar acesso à versão citada. [Reprodução](validacao/README.md) · [Patch do software](seti-rf-replay.patch) · [Replay da wheel](resultados/replay-wheel.jsonl)

## Seguimento com derivas fracionárias e orçamento fixo de revisão

A nova função `seti_rf.triage.search_tracks` soma o excesso de potência do alvo ao longo de trilhas com deriva. Cada integração tem a mediana local subtraída e é dividida por uma estimativa robusta do ruído. Quando uma trilha supera o limiar de detecção, o código mede o excesso no feixe de referência em três deslocamentos fixos na frequência. A marcação exige evidência integrada ou em pelo menos duas integrações e contraste de pelo menos 30% da potência normalizada do alvo. Essa exigência permite que um sinal brilhante tenha uma cópia fraca na referência e continue na fila. Ela depende dos níveis de ruído dos dois feixes. [Implementação](software/src/seti_rf/tracks.py)

Fixei os parâmetros antes de pontuar três novos pares de recortes, obtidos no segundo scan de 3, 8 e 9 de julho, em outra janela de frequência. As 576 injeções usaram as mesmas quatro classes e os mesmos seis níveis nominais de SNR do primeiro estudo. Nesta etapa a deriva e a posição inicial eram contínuas, com potência repartida entre dois canais vizinhos por integração. Cada pipeline recebeu os mesmos arrays de potência. Nenhuma injeção coincidiu, pelos dois extremos, com um hit que o respectivo buscador já produzisse no controle sem injeção. [Protocolo](validacao/protocolo_trilhas.txt) · [Manifestos dos seis recortes](resultados/fracionarias/entradas/)

| Resultado nas três observações com injeção | turboSETI + coincidência a 3 dB | Busca por trilhas + contraste |
|---|---:|---:|
| Hits no alvo | 173 | 355 |
| Hits para revisão | 82 | 193 |
| Protegidos detectados / injetados | 82/288 | 168/288 |
| Protegidos retidos / detectados | 79/82 (96,3%) | 168/168 (100%) |
| Protegidos retidos / injetados | 79/288 (27,4%) | 168/288 (58,3%) |
| Precisão das marcações entre hits rotulados | 81/84 (96,4%) | 148/148 (100%) |
| Falsos positivos entre protegidos detectados | 3/82 (3,7%) | 0/168 (0%) |
| Falsos negativos entre interferências detectadas | 3/84 (3,6%) | 25/173 (14,5%) |
| Hits sem rótulo marcados / detectados | 7/7 | 14/14 |

Os dois pipelines retiveram zero dos 48 protegidos de SNR 4 e zero dos 48 de SNR 8. Nos níveis 12, 24, 64 e 160, o pipeline anterior reteve respectivamente 0, 1, 32 e 46 protegidos, de 48 por nível. A nova busca reteve 24, 48, 48 e 48. A fila cresceu em todas as três datas. Dos 111 postos a mais na fila completa, 89 correspondiam ao aumento no número de protegidos e 22 ao aumento no número de interferências. Entre as 25 interferências restantes na nova fila, 23 tinham cópia em apenas duas integrações da referência. [Candidatos individuais](resultados/fracionarias/hits.csv) · [Injeções](resultados/fracionarias/injections.csv) · [Contagens por data](resultados/fracionarias/summary.csv)

**Com igual capacidade de revisão**, ordenei os hits prioritários pela pontuação de detecção no alvo, em ordem decrescente dentro de cada data. Usei 27, 28 e 27 postos, o tamanho das três filas do pipeline anterior. Este colocou 27, 25 e 27 protegidos nesses postos. A nova busca colocou 27, 28 e 27. Portanto, **três** dos 89 protegidos adicionais já estavam ao alcance de quem podia inspecionar os mesmos 82 registros. Os demais exigiam ampliar a revisão. A ordenação por escore é uma análise posterior. O resultado depende da mistura artificial de classes. [Recuperação em cada orçamento](resultados/fracionarias/review_budgets.csv) · [Figura do manuscrito](paper/review-budget.pdf)

Nos três controles naturais, o pipeline anterior encontrou e marcou oito hits. O novo encontrou e marcou 17. Uma reanálise retrospectiva dos dois fundos da confirmação antiga revelou uma diferença importante entre as faixas. Nesses fundos naturais, o novo buscador produziu 791 hits e manteve 30 para revisão, enquanto o pipeline anterior manteve um de 61. Com as injeções antigas, o novo pipeline reteve 122/192 protegidos, inclusive a injeção 173 de 10 de julho. Ela apresentou razão integrada referência/alvo de 0,116. Esses dois fundos participaram do diagnóstico da falha e não constituem nova confirmação. [Reanálise por hit](resultados/fracionarias/retrospective.csv)

No dev2, a nova função levou de 0,205 a 0,217 s por par, em seis buscas com dados em memória compartilhada no sistema de arquivos. A medição inclui a leitura dos arrays a partir de arquivos HDF5 já abertos. A execução convencional levou de 3,68 a 3,97 s por par, incluindo duas inicializações do turboSETI, escrita e leitura de DAT e triagem. As medições abrangem operações diferentes. Uma segunda execução com a wheel instalada reproduziu exatamente os arquivos completos de candidatos e injeções. Os 46 testes da distribuição passaram. [Tempos](resultados/fracionarias/timing.csv) · [Hashes da repetição](resultados/fracionarias/repeat.txt) · [Testes da wheel](resultados/fracionarias/wheel-tests.txt)

O artigo pode sustentar uma comparação de métodos com custo de revisão medido em candidatos. Para estimar economia de tempo de observador ou precisão em campo, ainda faltam rótulos independentes e cronometragem de revisão. As oito janelas pertencem à mesma campanha. A vantagem medida para o sinal com vazamento se refere à cópia de 10% na escala de ruído adotada.
