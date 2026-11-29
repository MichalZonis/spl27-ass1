#include "Request.h"
#include "Server.h"
#include "Model.h"

Request::Request(int id, const Model &model, int admissionCycle, std::string prompt)
    : id(id), model(model), admissionCycle(admissionCycle), tokens(model.tokenizer(prompt)),
      memoryBlocks(std::vector<std::size_t>()), reservedBlocks(0), theChoosenGPU(-1), processedTokens(0)
{
}
GenerativeRequest::GenerativeRequest(int id, const Model &model, int admissionCycle, std::string prompt, std::string scriptedOutput,
                                     std::size_t maxOutputTokens)
    : Request(id, model, admissionCycle, prompt), scriptedOutput(scriptedOutput), maxOutputTokens(maxOutputTokens), outputTokens(model.tokenizer(scriptedOutput)), prefixTokens(std::vector<std::string>())
{
}
EmbeddingRequest::EmbeddingRequest(int id, const Model &model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt), output(std::string())
{
}

int Request::getAdmissionCycle() const
{
    return admissionCycle;
}
int Request::getId() const
{
    return id;
}
const Model &Request::getModel() const
{
    return model;
}

bool EmbeddingRequest::finished() const
{
    return processedTokens == tokens.size();
}
bool GenerativeRequest::finished() const
{
    return processedTokens == tokens.size() + outputTokens.size() || processedTokens == tokens.size() + maxOutputTokens;
}
void GenerativeRequest::act(GPU &gpu)
{
    if (finished())
        return;
    std::size_t slot;

    if (!memoryBlocks.empty())
        slot = memoryBlocks.back();

    std::size_t t = processedTokens % (gpu.getBlockSize() / model.getEmbeddingSize());
    if (t == 0)
    {
        slot = gpu.allocateBlock(*this);
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
        reservedBlocks--;
    }

    if (processedTokens < tokens.size())
    {
        prefixTokens.push_back(tokens[processedTokens]);
    }
    else
    {
        prefixTokens.push_back(outputTokens[processedTokens - tokens.size()]);
    }

    model.generateTokenEmbedding(prefixTokens, gpu, slot, t * model.getEmbeddingSize());
    processedTokens++;

    t = processedTokens % (gpu.getBlockSize() / model.getEmbeddingSize());
    if (t == 0)
    {
        gpu.assignPrefixToBlock(slot, prefixTokens, model.getId());
    }
}
void EmbeddingRequest::act(GPU &gpu)
{
    if (finished())
        return;
    if (memoryBlocks.empty())
        return;
    std::vector<std::string> theActiveToken;
    theActiveToken.push_back(tokens[processedTokens]);
    model.generateTokenEmbedding(theActiveToken, gpu, memoryBlocks[0], 0);
    std::size_t runningSumSlot;
    std::size_t runningSumOffset;
    if (memoryBlocks.size() == 2)
    {
        runningSumSlot = memoryBlocks[1];
        runningSumOffset = 0;
    }
    else
    {
        runningSumSlot = memoryBlocks[0];
        runningSumOffset = model.getEmbeddingSize();
    }
    for (std::size_t i = 0; i < model.getEmbeddingSize(); i++)
    {
        gpu.writeToBlock(runningSumSlot, runningSumOffset + i, gpu.readFromBlock(runningSumSlot, runningSumOffset + i) + gpu.readFromBlock(memoryBlocks[0], i));
    }
    processedTokens++;
    output = "[";
    for (std::size_t i = 0; i < model.getEmbeddingSize(); i++)
    {
        output += std::to_string(gpu.readFromBlock(runningSumSlot, runningSumOffset + i) / static_cast<int>(processedTokens));
        if (i < (model.getEmbeddingSize() - 1))
            output += ", ";
    }
    output += "]";
}
void GenerativeRequest::reserveMemory(GPU &gpu)
{
    PrefixMatch pm = gpu.findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), getCacheableTokens());
    for (std::size_t blockId : pm.blockIds)
    {
        gpu.acquire(blockId);
        memoryBlocks.push_back(blockId);
    }

    for (std::size_t i = 0; i < pm.matchedTokens; ++i)
    {
        prefixTokens.push_back(tokens[i]);
    }
    processedTokens = pm.matchedTokens;

    std::size_t neededBlocks = gpu.getBlocksForMemory(getNeededMemory(gpu));
    gpu.reserve(neededBlocks, *this);
    reservedBlocks = neededBlocks;
}
void EmbeddingRequest::reserveMemory(GPU &gpu)
{
    std::size_t neededBlocks = gpu.getBlocksForMemory(getNeededMemory(gpu));
    gpu.reserve(neededBlocks, *this);
    reservedBlocks = neededBlocks;

    for (std::size_t i = 0; i < neededBlocks; ++i)
    {
        std::size_t slot = gpu.allocateBlock(*this);
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
        reservedBlocks--;
    }
}

void Request::deallocateMemory(GPU &gpu)
{
    gpu.unreserve(getNeedToUnreserve(), *this);
    reservedBlocks = 0;
    for (std::size_t blockId : memoryBlocks)
    {
        gpu.release(blockId);
    }
}
std::size_t GenerativeRequest::getNeedToUnreserve() const
{
    return reservedBlocks;
}
std::size_t EmbeddingRequest::getNeedToUnreserve() const
{
    return reservedBlocks;
}
std::string GenerativeRequest::getOutput() const
{
    if (outputTokens.size() > maxOutputTokens)
    {
        if (maxOutputTokens == 0)
        {
            return "";
        }

        std::string result;
        std::size_t wordsSeen = 0;
        bool inWord = false;

        for (char c : scriptedOutput)
        {
            bool isSpace = std::isspace(static_cast<unsigned char>(c)) != 0;

            if (!isSpace && !inWord)
            {
                inWord = true;
                ++wordsSeen;
                if (wordsSeen > maxOutputTokens)
                {
                    break;
                }
            }
            else if (isSpace && inWord)
            {
                inWord = false;
            }

            result += c;
        }

   
        while (!result.empty() && std::isspace(static_cast<unsigned char>(result.back())))
        {
            result.pop_back();
        }

        return result;
    }

    return scriptedOutput;
}
std::string EmbeddingRequest::getOutput() const
{
    return output;
}
std::size_t GenerativeRequest::getMaxNeededMemory() const
{
    return model.getEmbeddingSize() * (maxOutputTokens + tokens.size());
}
std::size_t EmbeddingRequest::getMaxNeededMemory() const
{
    return model.getEmbeddingSize() * 2;
}
std::size_t GenerativeRequest::getNeededMemory(const GPU &gpu) const
{
    return model.getEmbeddingSize() * (maxOutputTokens + tokens.size() - gpu.findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens).matchedTokens);
}
std::size_t EmbeddingRequest::getNeededMemory(const GPU &gpu) const
{
    return model.getEmbeddingSize() * 2;
}
std::vector<std::string> GenerativeRequest::getCacheableTokens() const
{
    return tokens;
}
void GenerativeRequest::allocateOneBlock(GPU &gpu, std::size_t slot) const
{
    gpu.addMemoryBlock(*this, slot);
}
void EmbeddingRequest::allocateOneBlock(GPU &gpu, std::size_t slot) const
{
    gpu.addMemoryBlock(*this, slot);
}
std::vector<std::string> EmbeddingRequest::getCacheableTokens() const
{
    return std::vector<std::string>();
}
Request *GenerativeRequest::clone(const Model &model) const
{
    auto newRequest = new GenerativeRequest(id, model, admissionCycle, "", scriptedOutput, maxOutputTokens);
    newRequest->tokens = tokens;
    newRequest->memoryBlocks = memoryBlocks;
    newRequest->reservedBlocks = reservedBlocks;
    newRequest->outputTokens = outputTokens;
    newRequest->prefixTokens = prefixTokens;
    newRequest->theChoosenGPU = theChoosenGPU;
    newRequest->processedTokens = processedTokens;
    return newRequest;
}
Request *EmbeddingRequest::clone(const Model &model) const
{
    auto newRequest = new EmbeddingRequest(id, model, admissionCycle, "");
    newRequest->tokens = tokens;
    newRequest->memoryBlocks = memoryBlocks;
    newRequest->reservedBlocks = reservedBlocks;
    newRequest->output = output;
    newRequest->theChoosenGPU = theChoosenGPU;
    newRequest->processedTokens = processedTokens;

    return newRequest;
}

GenerativeRequest::~GenerativeRequest()
{
}

EmbeddingRequest::~EmbeddingRequest()
{
}

Request::~Request() {}