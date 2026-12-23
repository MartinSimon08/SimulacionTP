% ejecutar_doe.m
% Ejecuta el Diseno Factorial Completo 4 x 3 (NumDoctors x PeakLimit)
% con 50 replicas independientes por tratamiento (600 corridas totales).
% Trabajo Final - Simulacion (Comision S42, UTN FRLP)
% Autores: Forlini, Simon Martin & Vetere, Ulises

function ejecutar_doe()
    modelPath = fullfile(fileparts(pwd), 'guardia_medica.slx');
    load_system(modelPath);
    modelName = 'guardia_medica';
    hws = get_param(modelName, 'ModelWorkspace');

    doctorsLevels = [1, 2, 3, 4];
    peakLevels    = [120, 240, 360];
    nReplicas     = 50;

    outCsv = fullfile(pwd, 'resultados_doe_simulink.csv');
    fid = fopen(outCsv, 'w');
    fprintf(fid, 'NumDoctors,PeakLimit,RunID,Wq_Mean,S_Mean,W_Mean,Rho_Mean\n');

    totalRuns = numel(doctorsLevels) * numel(peakLevels) * nReplicas;
    runCounter = 0;

    for k = doctorsLevels
        for pl = peakLevels
            hws.assignin('NumDoctors', k);
            hws.assignin('PeakLimit', pl);

            for r = 1:nReplicas
                runCounter = runCounter + 1;
                hws.assignin('SeedPeak',    10000 + r * 17);
                hws.assignin('SeedNonPeak', 20000 + r * 31);
                hws.assignin('SeedPrio',    30000 + r * 43);
                hws.assignin('SeedServ',    40000 + r * 59);

                simOut = sim(modelName, 'ReturnWorkspaceOutputs', 'on');
                wq_arr  = simOut.get('Wq_sim');
                s_arr   = simOut.get('S_sim');
                w_arr   = simOut.get('W_sim');
                rho_arr = simOut.get('rho_sim');

                fprintf(fid, '%d,%d,%d,%.6f,%.6f,%.6f,%.6f\n', ...
                    k, pl, r, wq_arr(end), s_arr(end), w_arr(end), rho_arr(end));
            end
            fprintf('Completado k=%d, PeakLimit=%d (%d/%d corridas)\n', k, pl, runCounter, totalRuns);
        end
    end

    fclose(fid);
    fprintf('DOE exportado en: %s\n', outCsv);
end
