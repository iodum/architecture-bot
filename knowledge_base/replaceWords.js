const fs = require('fs');
const path = require('path');

const replacementDict = require('./terms_map.json');

const processedDir = './processed';
if (!fs.existsSync(processedDir)) {
    fs.mkdirSync(processedDir);
}

function normalizeWhitespace(content) {
    // Заменяем все последовательности переносов строк и пробелов на один пробел
    return content.replace(/\s+/g, ' ').trim();
}

function processFile(filePath) {
    try {
        let content = fs.readFileSync(filePath, 'utf-8');

        // Нормализуем пробелы и переносы строк
        content = normalizeWhitespace(content);

        Object.entries(replacementDict).forEach(([pattern, replacement]) => {
            if (!/\$[0-9]/.test(replacement)) {
                content = content.replace(new RegExp(escapeRegExp(pattern), 'gi'), replacement);
                return;
            }

            const regex = new RegExp(pattern, 'gi');
            content = content.replace(regex, (match, ...groups) => {
                let result = replacement;
                groups.forEach((group, i) => {
                    if (group) result = result.replace(`$${i + 1}`, group);
                });

                result = result.replace(/\$[0-9]/g, '');
                return result;
            });
        });

        const newFileName = path.basename(filePath);
        fs.writeFileSync(path.join(processedDir, newFileName), content, 'utf-8');
        console.log(`Обработан: ${newFileName}`);

    } catch (error) {
        console.error(`Ошибка обработки ${path.basename(filePath)}:`, error.message);
    }
}

function escapeRegExp(string) {
    return string.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

try {
    const files = fs.readdirSync('./original').filter(f => f.endsWith('.txt'));
    if (files.length === 0) {
        process.exit(0);
    }

    console.log(`Найдено файлов: ${files.length}`);
    files.forEach(file => processFile(path.join('./original', file)));
    console.log('Готово! Результаты в папке processed');

} catch (error) {
    console.error('Ошибка чтения папки original:', error.message);
}
