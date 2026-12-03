function show_waves(matfile, band_hz)
% SHOW_WAVES  Replay the waves stored by wave_extract.py (waves only).
%   show_waves('results/waves/waves_EMXJ21_0321-059.mat', 8)
% Each frame shows the squares that belong to a wave, coloured by wave id,
% with an arrow per square in the local direction of travel.
% (Written without MATLAB at hand -- untested.)
if nargin < 2, band_hz = 8; end
S = load(matfile);
L = S.(sprintf('labels_%dHz', band_hz));      % rows x cols x T, 0 = no wave
D = S.(sprintf('dir_%dHz', band_hz));         % local direction (deg), NaN outside waves
G = double(S.info.G);
y0 = double(S.info.grid_y0); x0 = double(S.info.grid_x0);   % 0-based pixel origins
[cx, cy] = meshgrid(x0 + G/2 + 1, y0 + G/2 + 1);            % square centres, 1-based
W = S.waves([S.waves.band_hz] == band_hz);
fprintf('%d waves at %d Hz\n', numel(W), band_hz);
img = zeros(50, 50);
figure; colormap([1 1 1; lines(max(1, double(max(L(:)))))]);
for t = find(squeeze(any(any(L, 1), 2)))'
    img(:) = 0;
    for r = 1:size(L, 1)
        for c = 1:size(L, 2)
            if L(r, c, t) > 0
                img(y0(r) + (1:G), x0(c) + (1:G)) = double(L(r, c, t));
            end
        end
    end
    image(img + 1); axis image; hold on
    d = D(:, :, t); on = ~isnan(d);
    quiver(cx(on), cy(on), cosd(d(on)), sind(d(on)), 0.5, 'k', 'LineWidth', 1.2);
    contour(double(S.info.mask), [0.5 0.5], 'k');
    hold off
    title(sprintf('%d Hz, frame %d (%.2f s), waves: %s', band_hz, t, (t - 1) / S.info.FS, ...
        mat2str(unique(nonzeros(L(:, :, t)))')));
    drawnow; pause(0.03);
end
end
